# Kampüs Asistanı – RAG Tabanlı Sohbet Botu

COP4921 ATP – Applied Large Language Models dönem projesi.

Kurgusal **Kuzey Ufuk Üniversitesi** için öğrenci işleri / kampüs sorularını yanıtlayan bir sohbet botu.
Veri yapısı hocanın örnek verisiyle aynıdır (bilgi cümleleri + soru-cevap ikilileri). Hocanın
Harry Potter verisi de arayüzden seçilerek aynı botla kullanılabilir.

![Arayüz: hazır cevap, LLM cevabı ve takip sorusu](docs/arayuz_sohbet.png)

## Rapor ve Sunum

- 📄 [Proje Raporu (PDF)](docs/Kamp%C3%BCs%20Asistan%C4%B1%20%E2%80%93%20RAG%20Tabanl%C4%B1%20Sohbet%20Botu%20%28Proje%20Raporu%29.pdf)
- 📊 [Proje Sunumu (PPTX)](docs/Kamp%C3%BCs%20Asistan%C4%B1%20-%20Proje%20Sunumu.pptx)

## Akış

1. Soru, **1. FAISS indeksinde** (yalnızca veri setindeki sorular + sohbet soruları) aranır.
2. Kosinüs benzerliği **≥ eşik (0.75)** ise kayıtlı cevap döner — **LLM çağrılmaz**.
3. Değilse **2. FAISS indeksinden** (tüm veri: bilgi cümleleri + soru-cevaplar) sorunun kendisine en yakın **n = 5** satır bulunur.
   Takip sorusunda önceki soruyla birleştirilmiş aramanın satırları da sona eklenir.
4. Soru + bu satırlar + **son 3 soru-cevap** ile LLM çağrılır.
5. LLM, cevap satırlarda yoksa *“Üzgünüm, bu soruya elimdeki bilgilerle cevap veremiyorum.”* der;
   selamlaşma ve “sen kimsin” sorularına cevap verir.
6. Sorunun dili (Türkçe / İngilizce) tespit edilir ve cevap o dilde verilir.

| Bileşen | Seçim |
|---|---|
| 1. indeks (soru eşleştirme) | `emrecan/bert-base-turkish-cased-mean-nli-stsb-tr` + FAISS `IndexFlatIP` |
| 2. indeks (bağlam bulma) | `intfloat/multilingual-e5-base` + FAISS `IndexFlatIP` |
| LLM | Gemini `gemini-3.5-flash-lite` (varsayılan, ücretsiz) · Groq · Claude |
| Arayüz | Streamlit (yerel çalışır) |

Modeller ve eşik değeri ölçülerek seçildi: `esik_analizi.py` (50 test sorusu) ve rapordaki bağlam bulma ölçümü.

## Kurulum

```bash
pip install -r requirements.txt
copy .env.example .env        # sonra .env içine API anahtarını yazın (macOS/Linux: cp)
streamlit run app.py          # arayüz http://localhost:8501 adresinde açılır
```

Ücretsiz API anahtarı:
- **Gemini** (varsayılan): https://aistudio.google.com/apikey → `.env` içinde `GEMINI_API_KEY=...`
- **Groq**: https://console.groq.com/keys → `LLM_PROVIDER=groq`, `GROQ_API_KEY=...`

Anahtar arayüzün sol menüsüne de yapıştırılabilir. İlk çalıştırmada embedding modelleri
(Türkçe BERT ~440 MB, e5-base ~1.1 GB, MiniLM ~90 MB) Hugging Face'ten bir kez indirilir.

## Testler

```bash
python test_bot.py            # akış testi, sahte LLM ile (API anahtarı gerekmez)
python test_bot.py --gercek   # aynı konuşma gerçek LLM ile
python esik_analizi.py        # eşik değeri analizi (LLM'siz)
```

## Dosyalar

| Dosya | Görev |
|---|---|
| `app.py` | Streamlit arayüzü (sohbet ekranı, ayarlar, arka plan detayları) |
| `chatbot.py` | Botun çekirdeği: 2 FAISS indeksi, yönlendirme, dil tespiti, prompt, geçmiş |
| `llm.py` | Gemini / Groq / Claude için ortak LLM istemcisi (yeniden deneme, yedek model) |
| `config.py` | Modeller, eşik, n, geçmiş sayısı ve veri seti ayarları |
| `veri_olustur.py` | Kampüs veri setini Excel olarak üretir (`data/kampus_verisi.xlsx`) |
| `esik_analizi.py` | Eşik değerinin seçimi için test |
| `test_bot.py` | Uçtan uca akış testi |
| `data/` | `kampus_verisi.xlsx` ve hocanın `harry_potter_data_02.xlsx` dosyası |
| `docs/` | Proje raporu (PDF), sunum (PPTX) ve arayüz ekran görüntüleri |
