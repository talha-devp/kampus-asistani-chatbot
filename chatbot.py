"""
Chatbot çekirdeği (arayüzden bağımsız).

Akış:
  1) Soru, 1. FAISS indeksinde (sadece SORULAR) aranır.
     Benzerlik >= eşik  ->  hazır cevap döner, LLM ÇAĞRILMAZ.
  2) Değilse, 2. FAISS indeksinde (TÜM veri: bilgi cümleleri + soru-cevaplar)
     en yakın ilk n satır bulunur.
  3) Soru + bu n satır + son k soru-cevap (konuşma geçmişi) ile LLM çağrılır.
  4) LLM, bilgi satırlarında olmayan sorulara "cevap veremiyorum" der;
     selamlaşma / "sen kimsin" gibi sorulara kendisi cevap verir.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

import config
from llm import LLMClient, LLMError

# Rota isimleri (arayüzde gösterilir)
ROUTE_FAQ = "faq"            # 1. index eşleşmesi, LLM yok
ROUTE_LLM = "llm"            # 2. index + LLM
ROUTE_NO_ANSWER = "no_answer"  # LLM "cevap veremiyorum" dedi
ROUTE_ERROR = "error"        # LLM çağrısı başarısız


# ---------------------------------------------------------------------------
# Dil tespiti (Türkçe / İngilizce)
# ---------------------------------------------------------------------------
_TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
_TR_WORDS = {
    "ne", "nedir", "neler", "mi", "mu", "midir", "kac", "nasil", "nerede", "neden", "hangi",
    "kim", "kimdir", "var", "yok", "peki", "icin", "ve", "ile", "bir", "bu", "su", "o", "da",
    "de", "ki", "zaman", "merhaba", "selam", "naber", "olur", "olmali", "yapilir", "lazim",
    "tesekkurler", "sagol", "okul", "ders", "hafta", "ici", "sonu",
}
_EN_WORDS = {
    "the", "what", "when", "where", "who", "how", "why", "which", "is", "are", "was", "do",
    "does", "can", "could", "i", "you", "my", "your", "a", "an", "of", "to", "in", "on", "and",
    "or", "hello", "hi", "hey", "thanks", "thank", "please", "about", "there", "it", "he", "she",
}


def detect_language(text: str) -> str | None:
    """'tr', 'en' ya da belirsizse None. Türkçe harf varsa Türkçe; yoksa sık
    kullanılan kelimelere bakılır (Türkçe harfsiz yazılmış Türkçe de yakalanır)."""
    if any(ch in _TR_CHARS for ch in text):
        return "tr"
    words = re.findall(r"[a-z]+", text.lower())
    tr = sum(w in _TR_WORDS for w in words)
    en = sum(w in _EN_WORDS for w in words)
    if en > tr:
        return "en"
    if tr > en:
        return "tr"
    return None


LANGUAGE_LINE = {
    "tr": "Cevap dili: Türkçe.",
    "en": "Cevap dili: İngilizce (Answer in English, translating the information lines if needed).",
}


@dataclass
class BotResponse:
    answer: str
    route: str
    qa_score: float                     # 1. indeksteki en iyi benzerlik
    matched_question: str               # 1. indeksteki en yakın soru
    contexts: list[tuple[str, float]] = field(default_factory=list)  # 2. indeks sonuçları
    history_used: int = 0               # LLM'e verilen geçmiş soru-cevap sayısı
    seconds: float = 0.0
    language: str = "tr"                # sorunun tespit edilen dili


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------
def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.iloc[:, :2].copy()
    df.columns = ["content", "answer"]
    df["content"] = df["content"].astype(str).str.strip().str.strip('"').str.strip()
    df["answer"] = df["answer"].apply(lambda x: str(x).strip() if pd.notna(x) and str(x).strip() else None)
    df = df[df["content"].str.len() > 0]
    return df.drop_duplicates(subset=["content"]).reset_index(drop=True)


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ana veri, sohbet verisi) döndürür. Sohbet sayfası yoksa boş tablo."""
    sheets = pd.read_excel(path, sheet_name=None)
    names = list(sheets)
    main_df = _clean(sheets[names[0]])
    small_df = _clean(sheets["smalltalk"]) if "smalltalk" in sheets else pd.DataFrame(columns=["content", "answer"])
    return main_df, small_df


# ---------------------------------------------------------------------------
# Embedding modeli (tüm botlar tarafından paylaşılır)
# ---------------------------------------------------------------------------
_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedder(name: str) -> SentenceTransformer:
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = SentenceTransformer(name, device="cpu")
    return _MODEL_CACHE[name]


class SemanticIndex:
    """Normalize edilmiş embedding + FAISS IndexFlatIP  =>  cosine benzerliği.

    E5 gibi arama modelleri sorgu ve dokümanın başına farklı önek ister
    ("query: " / "passage: "); diğer modellerde önekler boştur.
    """

    def __init__(self, texts: list[str], embedder: SentenceTransformer,
                 query_prefix: str = "", passage_prefix: str = ""):
        self.texts = texts
        self.embedder = embedder
        self.query_prefix = query_prefix
        vectors = self.encode([passage_prefix + t for t in texts])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype="float32")

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self.texts))
        scores, ids = self.index.search(self.encode([self.query_prefix + query]), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


# ---------------------------------------------------------------------------
# Bot
# ---------------------------------------------------------------------------
class ChatBot:
    def __init__(self, dataset: dict, llm: LLMClient | None = None):
        self.cfg = dataset
        self.bot_name = dataset["bot_name"]
        self.language = dataset.get("language", "tr")  # veri setinin (hazır cevapların) dili
        self.llm = llm or LLMClient()
        self.history: list[tuple[str, str]] = []

        main_df, small_df = load_dataset(dataset["path"])
        self.embedding_model = dataset["embedding_model"]      # 1. indeks: soru-soru benzerliği
        self.retrieval_model = dataset["retrieval_model"]      # 2. indeks: soru-bilgi araması
        embedder = get_embedder(self.embedding_model)

        # --- 1. İNDEKS: sadece sorular (veri setindeki Q&A + sohbet soruları)
        qa_df = pd.concat([main_df[main_df["answer"].notna()], small_df], ignore_index=True)
        self.qa_questions = qa_df["content"].tolist()
        self.qa_answers = qa_df["answer"].tolist()
        self.qa_index = SemanticIndex(self.qa_questions, embedder)

        # --- 2. İNDEKS: tüm veri (bilgi cümleleri + soru-cevap satırları)
        self.all_rows = [
            f"{r.content} {r.answer}" if pd.notna(r.answer) else r.content
            for r in main_df.itertuples()
        ]
        q_prefix, p_prefix = dataset.get("retrieval_prefixes", ("", ""))
        self.all_index = SemanticIndex(self.all_rows, get_embedder(self.retrieval_model), q_prefix, p_prefix)

        self.stats = {
            "qa_pairs": int(main_df["answer"].notna().sum()),
            "facts": int(main_df["answer"].isna().sum()),
            "smalltalk": len(small_df),
        }

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.history.clear()

    def retrieve(self, question: str, top_n: int) -> list[tuple[str, float]]:
        """2. indeksten sorunun kendisine en yakın top_n satır.

        Takip sorularında ("peki başvurular ne zaman?") soru tek başına
        anlamsız kalabilir; bu yüzden konuşma geçmişi varsa önceki soruyla
        birleştirilmiş hali de aranır ve onun ilk top_n satırından henüz
        listede olmayanlar sona eklenir. Sorunun kendi sonuçları her zaman
        başta kaldığı için bağımsız bir soru bundan etkilenmez.
        """
        chosen: dict[int, float] = dict(self.all_index.search(question, top_n))
        if self.history:
            for i, s in self.all_index.search(f"{self.history[-1][0]} {question}", top_n):
                chosen.setdefault(i, s)
        return [(self.all_rows[i], s) for i, s in chosen.items()]

    def system_prompt(self) -> str:
        return (
            f'Sen "{self.bot_name}" adlı bir sohbet botusun. Görevin {self.cfg["domain"]} '
            f"hakkındaki soruları yanıtlamak.\n"
            "Kurallar:\n"
            "1. Yalnızca kullanıcı mesajındaki 'Bilgi satırları'nı ve önceki konuşmayı kullan. "
            "Kendi genel bilgini kullanma, bilgi uydurma.\n"
            "2. Sorunun cevabı bilgi satırlarında yoksa ya da soru bu alanla ilgili değilse "
            f'yalnızca şu cümleyi yaz: Türkçe soruda "{config.NO_ANSWER_TR}", '
            f'İngilizce soruda "{config.NO_ANSWER_EN}"\n'
            "3. Selamlaşma, teşekkür, vedalaşma ve 'sen kimsin / ne yapabilirsin' gibi sohbet "
            "sorularına kısa ve nazik cevap ver; bunlar için bilgi satırı gerekmez.\n"
            "4. Takip sorularında ('peki o ne zaman?', 'onun şartı ne?') neyin kastedildiğini "
            "önceki konuşmadan anla.\n"
            "5. Cevabı kullanıcı mesajının sonundaki 'Cevap dili' satırında yazan dilde ver; "
            "bilgi satırları başka dilde olsa bile gerekirse çevir. Kısa ve net (1-3 cümle) ol. "
            "Bilgi satırlarının numarasından veya varlığından bahsetme."
        )

    def build_messages(self, question: str, contexts: list[tuple[str, float]], history_turns: int,
                       language: str = "tr") -> list[dict]:
        messages: list[dict] = []
        past = self.history[-history_turns:] if history_turns > 0 else []
        for q, a in past:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})
        context_text = "\n".join(f"{i}. {text}" for i, (text, _) in enumerate(contexts, 1))
        messages.append({
            "role": "user",
            "content": f"Bilgi satırları:\n{context_text}\n\nSoru: {question}\n\n{LANGUAGE_LINE[language]}",
        })
        return messages

    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        threshold: float | None = None,
        top_n: int = config.TOP_N,
        history_turns: int = config.HISTORY_TURNS,
    ) -> BotResponse:
        start = time.perf_counter()
        question = question.strip()
        if threshold is None:
            threshold = self.cfg.get("threshold", config.QA_THRESHOLD)

        language = detect_language(question) or self.language

        # ---------- ADIM 1: soru indeksinde ara
        idx, qa_score = self.qa_index.search(question, 1)[0]
        matched = self.qa_questions[idx]

        # Hazır cevaplar veri setinin dilinde; soru başka dildeyse LLM yoluna gider (çevirerek cevaplar)
        if qa_score >= threshold and language == self.language:
            answer = self.qa_answers[idx]
            self.history.append((question, answer))
            return BotResponse(answer, ROUTE_FAQ, qa_score, matched,
                               seconds=time.perf_counter() - start, language=language)

        # ---------- ADIM 2: tüm veri indeksinden ilk n satır
        contexts = self.retrieve(question, top_n)

        # ---------- ADIM 3: LLM çağrısı (soru + n satır + geçmiş)
        messages = self.build_messages(question, contexts, history_turns, language)
        used = (len(messages) - 1) // 2
        try:
            answer = self.llm.generate(self.system_prompt(), messages)
        except LLMError as exc:
            return BotResponse(f"⚠️ {exc}", ROUTE_ERROR, qa_score, matched, contexts, used,
                               time.perf_counter() - start, language)

        if not answer:
            answer = config.NO_ANSWER[language]
        route = ROUTE_NO_ANSWER if self._is_no_answer(answer) else ROUTE_LLM
        self.history.append((question, answer))
        return BotResponse(answer, route, qa_score, matched, contexts, used,
                           time.perf_counter() - start, language)

    def _is_no_answer(self, answer: str) -> bool:
        norm = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())
        markers = ("cevap veremiyorum", "yanıt veremiyorum", "can't answer", "cannot answer")
        return (any(norm(sentence) in norm(answer) for sentence in config.NO_ANSWER.values())
                or any(m in answer.lower() for m in markers))
