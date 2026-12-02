"""Projenin tüm ayarları tek yerde."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------------------------
# Embedding (semantic search) modelleri – veri setinin diline göre seçilir.
# Türkçe model, esik_analizi.py ile 4 model arasından karşılaştırılarak seçildi.
# ---------------------------------------------------------------------------
TURKISH_EMBEDDING_MODEL = os.getenv(
    "TURKISH_EMBEDDING_MODEL", "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"
)
# 2. indeks (soru -> bilgi cümlesi araması) için arama amaçlı eğitilmiş model.
RETRIEVAL_MODEL = os.getenv("RETRIEVAL_MODEL", "intfloat/multilingual-e5-base")
ENGLISH_EMBEDDING_MODEL = os.getenv(
    "ENGLISH_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------------------------------------------------------------------
# Varsayılan bot parametreleri (arayüzden de değiştirilebilir)
# ---------------------------------------------------------------------------
QA_THRESHOLD = float(os.getenv("QA_THRESHOLD", "0.75"))  # 1. index eşik değeri (cosine)
TOP_N = int(os.getenv("TOP_N", "5"))                      # 2. index'ten gelecek satır sayısı
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "3"))      # LLM'e verilecek geçmiş soru-cevap sayısı

# ---------------------------------------------------------------------------
# LLM sağlayıcısı: gemini | groq | anthropic
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_MODELS = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    "groq": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"),
}
# Seçili model yoğunluk/kota nedeniyle cevap vermezse sırayla denenecek yedekler
LLM_FALLBACKS = {
    "gemini": ["gemini-3.8-flash", "gemini-3.1-flash-lite"],
    "groq": ["llama-3.1-8b-instant"],
    "anthropic": [],  # Claude tarafında sunucu taraflı fallback açık
}
LLM_API_KEYS = {
    "gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    "groq": os.getenv("GROQ_API_KEY"),
    "anthropic": os.getenv("ANTHROPIC_API_KEY"),
}

# ---------------------------------------------------------------------------
# Veri setleri (arayüzde seçilebilir)
# ---------------------------------------------------------------------------
NO_ANSWER_TR = "Üzgünüm, bu soruya elimdeki bilgilerle cevap veremiyorum."
NO_ANSWER_EN = "Sorry, I can't answer that question with the information I have."
NO_ANSWER = {"tr": NO_ANSWER_TR, "en": NO_ANSWER_EN}

DATASETS = {
    "Kampüs Asistanı (Kuzey Ufuk Üniversitesi)": {
        "path": BASE_DIR / "data" / "kampus_verisi.xlsx",
        "bot_name": "Kampüs Asistanı",
        "language": "tr",
        "embedding_model": TURKISH_EMBEDDING_MODEL,
        "retrieval_model": RETRIEVAL_MODEL,
        "retrieval_prefixes": ("query: ", "passage: "),
        "threshold": QA_THRESHOLD,
        "domain": "kurgusal Kuzey Ufuk Üniversitesi'nin öğrenci işleri, akademik kuralları ve kampüs hizmetleri",
        "no_answer": NO_ANSWER_TR,
        "examples": [
            "Ders kaydı ne zaman yapılıyor?",
            "Kütüphaneden kaç kitap alabilirim?",
            "Erasmus'a başvurmak için ortalamam kaç olmalı?",
            "Peki başvurular hangi ayda?",
            "Kampüste kaç öğrenci kulübü var?",
            "Okulun futbol takımı hangi ligde?",
            "When does the library close on weekends?",
        ],
    },
    "Harry Potter (hocanın örnek verisi)": {
        "path": BASE_DIR / "data" / "harry_potter_data_02.xlsx",
        "bot_name": "Hogwarts Helper",
        "language": "en",
        "embedding_model": ENGLISH_EMBEDDING_MODEL,
        "retrieval_model": RETRIEVAL_MODEL,  # çok dilli: Türkçe soruyla İngilizce satır da bulunur
        "retrieval_prefixes": ("query: ", "passage: "),
        "threshold": 0.75,
        "domain": "the Harry Potter universe",
        "no_answer": NO_ANSWER_EN,
        "examples": [
            "Who teaches Potions?",
            "What is Buckbeak?",
            "Who is Harry's godfather?",
            "Where was he imprisoned?",
            "What is the capital of France?",
        ],
    },
}
