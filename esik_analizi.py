"""
Eşik değeri analizi (LLM çağrısı yapmaz).

İki tür test sorusu hazırlanır:
  - POZİTİF : veri setindeki bir sorunun farklı ifade edilmiş hali
              -> 1. indekste doğru soruyla, eşiğin ÜSTÜNDE eşleşmeli
  - NEGATİF : veri setinde hazır cevabı olmayan sorular (bilgi cümlelerinden
              cevaplanabilenler + alan dışı sorular)
              -> eşiğin ALTINDA kalmalı (LLM'e gitmeli)

Her eşik değeri için doğruluk hesaplanır.  Çalıştırma: python esik_analizi.py
"""
import numpy as np

import config
from chatbot import ChatBot

DATASET = config.DATASETS["Kampüs Asistanı (Kuzey Ufuk Üniversitesi)"]

# (farklı ifade edilmiş soru, veri setindeki karşılığı – birden fazla kabul edilebilir karşılık için tuple)
POSITIVE = [
    ("Ders kayıtları hangi tarihlerde?", "Ders kaydı ne zaman yapılır?"),
    ("Derslere kayıt ne zaman yapılıyor?", "Ders kaydı ne zaman yapılır?"),
    ("Ekle bırak haftası ne zaman?", "Ekle-bırak dönemi ne zaman?"),
    ("Okul ne zaman başlıyor?", "Dersler ne zaman başlıyor?"),
    ("Ara sınavlar ne zaman yapılacak?", "Vize sınavları ne zaman?"),
    ("Final haftası hangi tarihte?", "Final sınavları ne zaman?"),
    ("Devamsızlık hakkım ne kadar?", "Devamsızlık sınırı nedir?"),
    ("Ortalama nasıl hesaplanıyor?", "Not ortalaması nasıl hesaplanır?"),
    ("Vize ile final notun yüzde kaçını oluşturuyor?", "Vize ve finalin not ortalamasına etkisi nedir?"),
    ("Mazeret sınavı başvurusu nasıl yapılır?", "Mazeret sınavına nasıl başvurabilirim?"),
    ("Çift anadal şartları neler?", "Çift anadal yapmak için şartlar nelerdir?"),
    ("Erasmus'a başvurmak için ne gerekiyor?", "Erasmus başvuru şartları nelerdir?"),
    ("Staj kaç gün?", "Zorunlu staj ne kadar sürüyor?"),
    ("Okul ücretini taksitle ödemek mümkün mü?", "Harç ücretini taksitle ödeyebilir miyim?"),
    ("Kütüphane kaçta açılıyor?", "Kütüphane saat kaçta açılıyor?"),
    ("Kütüphaneden en fazla kaç kitap alınabilir?", "Kütüphaneden kaç kitap alabilirim?"),
    ("Yemekhane kaçta açık?", "Yemekhane saatleri nedir?"),
    ("Yemek ücreti ne kadar?", "Yemekhanede bir öğün ne kadar?"),
    ("Kampüs servisi var mı?", "Kampüse servis var mı?"),
    ("Öğrenci kartımı kaybettim, ne yapmam lazım?", "Öğrenci kartımı kaybettim ne yapmalıyım?"),
    ("Öğrenci belgesi nasıl alınır?", "Öğrenci belgesini nereden alabilirim?"),
    ("Mezuniyet için kaç AKTS lazım?", "Mezun olmak için kaç AKTS gerekir?"),
    ("Kayıt dondurmak mümkün mü?", "Kaydımı dondurabilir miyim?"),
    ("Rektör kimdir?", "Okulun rektörü kim?"),
    ("Hangi fakülteler bulunuyor?", "Üniversitede hangi fakülteler var?"),
    ("Merhabalar", ("Merhaba", "Selam")),
    ("Sen kimsin ki?", "Sen kimsin?"),
    ("Çok teşekkürler", ("Teşekkürler", "Teşekkür ederim")),
]

NEGATIVE = [
    # bilgi cümlelerinde cevabı var ama hazır soru-cevabı yok
    "Bahar dönemi ne zaman başlıyor?",
    "Yaz okulu kaç hafta sürüyor?",
    "Kitap ödünç süresini uzatabilir miyim?",
    "Yurt ücreti ne kadar?",
    "Kampüste kaç öğrenci kulübü var?",
    "Peşin ödemede indirim var mı?",
    "Kardeş indirimi var mı?",
    "Mezuniyet töreni ne zaman?",
    "Hukuk fakültesinin dekanı kim?",
    "Yeni kulüp kurmak için kaç imza gerekir?",
    "Sınav sonuçlarına nasıl itiraz ederim?",
    "Diplomamı ne zaman alabilirim?",
    "Azami öğrenim süresi kaç yıl?",
    "Yüksek onur öğrencisi olmak için ortalama kaç olmalı?",
    "Final sınavına giremezsem mazeret sınavı var mı?",
    "Spor merkezi kaçta kapanıyor?",
    # alan dışı
    "Türkiye'nin başkenti neresi?",
    "Bugün hava nasıl olacak?",
    "Bana bir fıkra anlatır mısın?",
    "Okulun futbol takımı hangi ligde?",
    "Bitcoin fiyatı ne kadar?",
    "Python'da liste nasıl sıralanır?",
]


def main() -> None:
    bot = ChatBot(DATASET)
    pos_scores, pos_correct = [], []
    print("\nPOZİTİF (eşleşmesi beklenen) sorular")
    print("-" * 90)
    for q, expected in POSITIVE:
        idx, score = bot.qa_index.search(q, 1)[0]
        accepted = expected if isinstance(expected, tuple) else (expected,)
        ok = bot.qa_questions[idx] in accepted
        pos_scores.append(score)
        pos_correct.append(ok)
        print(f"{score:.3f} {'✓' if ok else '✗'}  {q:48s} -> {bot.qa_questions[idx]}")

    neg_scores = []
    print("\nNEGATİF (LLM'e gitmesi beklenen) sorular")
    print("-" * 90)
    for q in NEGATIVE:
        idx, score = bot.qa_index.search(q, 1)[0]
        neg_scores.append(score)
        print(f"{score:.3f}    {q:48s} -> {bot.qa_questions[idx]}")

    pos_scores, neg_scores = np.array(pos_scores), np.array(neg_scores)
    pos_correct = np.array(pos_correct)
    total = len(pos_scores) + len(neg_scores)

    print("\nEşik   Doğru hazır cevap  Yanlış hazır cevap  Gereksiz LLM  Doğruluk")
    print("-" * 72)
    best = None
    for t in np.arange(0.60, 0.96, 0.05):
        tp = int(((pos_scores >= t) & pos_correct).sum())        # doğru soruyla eşleşti
        fp = int((neg_scores >= t).sum() + ((pos_scores >= t) & ~pos_correct).sum())  # yanlış hazır cevap
        fn = int((pos_scores < t).sum())                          # LLM'e gitti (zararsız ama maliyetli)
        acc = (tp + int((neg_scores < t).sum())) / total
        print(f"{t:.2f}   {tp:>8d}/{len(pos_scores)}        {fp:>8d}            {fn:>5d}        {acc:.2%}")
        if best is None or acc > best[1]:
            best = (t, acc)
    print(f"\nEn yüksek doğruluk: eşik {best[0]:.2f} ({best[1]:.2%})")


if __name__ == "__main__":
    main()
