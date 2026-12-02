"""
Botun akışını API anahtarı olmadan test eder.
Gerçek LLM yerine, kendisine ne gönderildiğini kaydeden sahte bir LLM kullanılır.

Çalıştırma:  python test_bot.py
Gerçek LLM ile denemek için:  python test_bot.py --gercek
"""
import sys

import config
from chatbot import ChatBot
from llm import LLMClient


class FakeLLM:
    """LLM'e giden isteği kaydeder, sabit bir cevap döner."""
    def __init__(self):
        self.calls = []

    def generate(self, system, messages):
        self.calls.append(messages)
        return "(sahte LLM cevabı)"


def show(res):
    print(f"   rota={res.route:9s} skor={res.qa_score:.3f}  en yakın soru: {res.matched_question}")
    for text, score in res.contexts:
        print(f"      [{score:.3f}] {text}")
    print(f"   CEVAP: {res.answer}\n")


def main():
    real = "--gercek" in sys.argv
    llm = LLMClient() if real else FakeLLM()
    bot = ChatBot(config.DATASETS["Kampüs Asistanı (Kuzey Ufuk Üniversitesi)"], llm=llm)

    conversation = [
        "Merhaba",                                   # sohbet -> hazır cevap
        "Ders kayıtları hangi tarihlerde?",          # Q&A -> hazır cevap
        "Erasmus için ortalamam kaç olmalı?",        # Q&A
        "Peki başvurular hangi ayda yapılıyor?",     # takip sorusu -> LLM + geçmiş
        "Yurt ücreti ne kadar?",                     # sadece bilgi cümlesinde var -> LLM
        "Okulun futbol takımı hangi ligde?",         # veride yok -> "cevap veremiyorum"
        "Sen kimsin?",
        "When does the library close on weekends?",  # İngilizce -> İngilizce cevap
        "And on weekdays?",                          # İngilizce takip sorusu
        "Hello, who are you?",                       # İngilizce selamlama (Türkçe hazır cevap dönmemeli)
        "Who is the football coach?",                # İngilizce, veride yok
    ]
    for q in conversation:
        print(f"SORU: {q}", flush=True)
        show(bot.ask(q))
        if real and getattr(llm, "attempt_log", None):
            print("   (denemeler: " + " | ".join(llm.attempt_log) + f"; cevaplayan: {llm.last_model})")

    if not real:
        assert bot.history[0][1].startswith("Merhaba! Ben Kampüs Asistanı")
        # takip sorusunun LLM çağrısında önceki Erasmus sorusu geçmişte olmalı
        follow = next(c for c in llm.calls if "Peki başvurular" in c[-1]["content"])
        assert any("Erasmus" in m["content"] for m in follow[:-1]), "geçmiş LLM'e gitmedi"
        assert len(follow) == 2 * config.HISTORY_TURNS + 1
        # takip sorusunun bağlamına Erasmus başvuru satırı gelmiş olmalı
        assert "Erasmus başvuruları her yıl Şubat" in follow[-1]["content"], "takip sorusu için doğru bağlam yok"
        # Erasmus not şartı satırı bulunmuş olmalı
        erasmus = next(c for c in llm.calls if "Erasmus için ortalamam" in c[-1]["content"])
        assert "en az 2.20" in erasmus[-1]["content"], "Erasmus not şartı bağlama gelmedi"
        # bağımsız soru, önceki konunun satırlarıyla bozulmamalı
        yurt = next(c for c in llm.calls if "Yurt ücreti" in c[-1]["content"])
        assert "9.500 TL" in yurt[-1]["content"], "yurt ücreti satırı bağlama gelmedi"
        # İngilizce sorularda LLM'e İngilizce cevap talimatı gitmeli, Türkçe sorularda gitmemeli
        weekend = next(c for c in llm.calls if "library close" in c[-1]["content"])
        assert "Answer in English" in weekend[-1]["content"], "İngilizce cevap talimatı yok"
        assert "hafta sonu 10:00-20:00" in weekend[-1]["content"], "kütüphane satırı bağlama gelmedi"
        assert "Cevap dili: Türkçe" in yurt[-1]["content"]
        # İngilizce selamlama Türkçe hazır cevaba değil LLM'e gitmeli
        assert any("Hello, who are you?" in c[-1]["content"] for c in llm.calls)
        print("✓ Testler geçti: hazır cevap, LLM yönlendirme ve geçmiş aktarımı çalışıyor.")


if __name__ == "__main__":
    main()
