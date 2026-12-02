"""
LLM istemcisi.  Üç sağlayıcıyı aynı arayüzle kullanır:

    llm = LLMClient("gemini")
    cevap = llm.generate(system_prompt, messages)

messages: [{"role": "user" | "assistant", "content": "..."}]  (en sonda kullanıcı mesajı)

- gemini    : Google AI Studio'dan ÜCRETSİZ API key alınabilir (önerilen)
- groq      : console.groq.com'dan ÜCRETSİZ API key alınabilir
- anthropic : Claude (ücretli API key)
"""
from __future__ import annotations

import time

import httpx

import config

TIMEOUT_SECONDS = 20  # tek bir LLM isteği en fazla bu kadar bekler
TOTAL_BUDGET_SECONDS = 45  # yeniden denemeler + yedek modeller dahil toplam üst sınır


class LLMError(RuntimeError):
    """LLM çağrısında oluşan, kullanıcıya gösterilecek hata."""


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = (provider or config.LLM_PROVIDER).lower()
        if self.provider not in config.LLM_MODELS:
            raise LLMError(f"Bilinmeyen LLM sağlayıcısı: {self.provider}")
        self.model = model or config.LLM_MODELS[self.provider]
        self.api_key = config.LLM_API_KEYS.get(self.provider)
        self._client = None
        self.last_model: str | None = None
        self.attempt_log: list[str] = []

    # ------------------------------------------------------------------
    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if not self.api_key:
            raise LLMError(
                f"{self.provider} için API anahtarı bulunamadı. "
                f".env dosyasına anahtarınızı ekleyin (bkz. README)."
            )
        if self._client is None:
            if self.provider == "gemini":
                from google import genai
                from google.genai import types
                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(
                        timeout=TIMEOUT_SECONDS * 1000,  # ms
                        # açılan bağlantı 2 dk açık kalsın: her soruda yeni SSL el sıkışması olmasın
                        client_args={"limits": httpx.Limits(max_keepalive_connections=5, keepalive_expiry=120)},
                    ),
                )
            elif self.provider == "groq":
                from groq import Groq
                self._client = Groq(api_key=self.api_key, timeout=TIMEOUT_SECONDS)
            elif self.provider == "anthropic":
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key, timeout=TIMEOUT_SECONDS)
        return self._client

    # ------------------------------------------------------------------
    def generate(self, system: str, messages: list[dict]) -> str:
        """Seçili modeli çağırır. Hata türüne göre:
        - bağlantı/SSL hatası  -> aynı modeli yeni bağlantıyla hemen tekrar dener (en fazla 10 kez)
        - yoğunluk/kota (503, 429) -> 2 sn bekleyip bir kez daha dener, sonra yedek modele geçer
        - model bulunamadı     -> doğrudan yedek modele geçer
        - yanlış anahtar       -> denemeden hata verir
        """
        self._get_client()  # anahtar yoksa hemen anlaşılır hata ver
        models = [self.model] + [m for m in config.LLM_FALLBACKS.get(self.provider, []) if m != self.model]
        last_exc: Exception | None = None
        self.attempt_log = []
        deadline = time.monotonic() + TOTAL_BUDGET_SECONDS
        conn_retries = 0
        for model in models:
            busy_retries = 0
            while True:
                if time.monotonic() > deadline:
                    raise LLMError(f"LLM {TOTAL_BUDGET_SECONDS} sn içinde cevap vermedi ({self.provider}): {last_exc}")
                try:
                    answer = self._call(self._get_client(), model, system, messages)
                    self.last_model = model
                    return answer
                except LLMError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    self.attempt_log.append(f"{model}: {str(exc)[:80]}")
                    if _is_permanent(exc):
                        raise LLMError(f"LLM çağrısı başarısız oldu ({self.provider}): {exc}") from exc
                    if _is_connection_error(exc) and conn_retries < 10:
                        conn_retries += 1
                        self._client = None  # bozuk SSL oturumu: bağlantıyı sıfırla
                        time.sleep(0.3)
                        continue
                    if _is_transient(exc) and busy_retries < 1:
                        busy_retries += 1
                        time.sleep(2)
                        continue
                    break  # sıradaki (yedek) modele geç
        raise LLMError(f"LLM çağrısı başarısız oldu ({self.provider}): {last_exc}") from last_exc

    def warm_up(self) -> bool:
        """Bağlantıyı önceden açar (uygulama açılırken arka planda çağrılır);
        böylece ilk soru SSL el sıkışmasını beklemez. Hata olursa sessizce geçer."""
        if not self.api_key:
            return False
        for _ in range(10):
            try:
                client = self._get_client()
                if self.provider == "gemini":
                    client.models.get(model=self.model)
                else:
                    client.models.list()
                return True
            except Exception as exc:
                if _is_connection_error(exc):
                    self._client = None
                    time.sleep(0.3)
                    continue
                return False
        return False

    def _call(self, client, model, system, messages) -> str:
        if self.provider == "gemini":
            return self._gemini(client, model, system, messages)
        if self.provider == "groq":
            return self._groq(client, model, system, messages)
        return self._anthropic(client, model, system, messages)

    # ---------------------------- sağlayıcılar -------------------------
    def _gemini(self, client, model, system, messages) -> str:
        from google.genai import types

        contents = [
            types.Content(
                role="user" if m["role"] == "user" else "model",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in messages
        ]
        resp = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.2),
        )
        return (resp.text or "").strip()

    def _groq(self, client, model, system, messages) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, *messages],
            temperature=0.2,
        )
        return (resp.choices[0].message.content or "").strip()

    def _anthropic(self, client, model, system, messages) -> str:
        resp = client.beta.messages.create(
            model=model,
            max_tokens=4096,
            system=system,
            messages=messages,
            output_config={"effort": "low"},  # kısa sohbet cevapları için yeterli
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise LLMError("Model bu isteği yanıtlamayı reddetti.")
        return "".join(b.text for b in resp.content if b.type == "text").strip()


_TRANSIENT = ("503", "429", "500", "502", "504", "unavailable", "resource_exhausted", "overloaded",
              "high demand", "rate limit", "timeout", "timed out", "ssl", "connection", "temporarily")
_PERMANENT = ("api key not valid", "invalid api key", "invalid_api_key", "authentication",
              "401", "403", "permission_denied")


def _is_transient(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in _TRANSIENT)


def _is_connection_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "ssl" in text or "connection" in text


def _is_permanent(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in _PERMANENT)
