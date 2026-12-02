"""
Arayüz (Streamlit).  Çalıştırma:   streamlit run app.py
Tarayıcıda http://localhost:8501 adresinde açılır; tamamen yerel çalışır.
"""
import threading

import streamlit as st

import config
from chatbot import ROUTE_ERROR, ROUTE_FAQ, ROUTE_LLM, ROUTE_NO_ANSWER, ChatBot
from llm import LLMClient

st.set_page_config(page_title="Kampüs Asistanı", page_icon="🎓", layout="wide")

st.markdown(
    """
    <style>
      .route {display:inline-block;font-size:0.78rem;padding:2px 10px;border-radius:999px;
              margin-top:6px;font-weight:600;}
      .route-faq {background:#e3f6ea;color:#17663a;}
      .route-llm {background:#e6effc;color:#1d4f91;}
      .route-no_answer {background:#fdf0e1;color:#8a4b0f;}
      .route-error {background:#fde4e4;color:#9b1c1c;}
      .block-container {padding-top:2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_llm(provider: str, model: str, api_key: str | None) -> LLMClient:
    """LLM istemcisi tek sefer oluşturulur ve bağlantısı açık tutulur; bağlantı
    arka planda önceden açılır (ilk soru beklemesin diye)."""
    llm = LLMClient(provider, model)
    threading.Thread(target=llm.warm_up, daemon=True).start()
    return llm


@st.cache_resource(show_spinner="Embedding modeli ve FAISS indeksleri hazırlanıyor...")
def load_bot(dataset_name: str) -> ChatBot:
    return ChatBot(config.DATASETS[dataset_name])


# ---------------------------------------------------------------------------
# Kenar çubuğu: ayarlar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Ayarlar")
    dataset_name = st.selectbox("Veri seti", list(config.DATASETS))

    st.subheader("LLM")
    providers = list(config.LLM_MODELS)
    provider = st.selectbox(
        "Sağlayıcı", providers, index=providers.index(config.LLM_PROVIDER)
        if config.LLM_PROVIDER in providers else 0,
        help="gemini ve groq ücretsiz API anahtarı verir.",
    )
    model = st.text_input("Model", config.LLM_MODELS[provider])
    if not config.LLM_API_KEYS.get(provider):
        key = st.text_input(f"{provider} API anahtarı", type="password",
                            help="İsterseniz .env dosyasına da yazabilirsiniz.")
        if key:
            config.LLM_API_KEYS[provider] = key.strip()
    st.caption("🔑 Anahtar: " + ("tanımlı ✅" if config.LLM_API_KEYS.get(provider) else "yok ❌"))

    st.subheader("Arama parametreleri")
    threshold = st.slider("Soru eşleşme eşiği (1. indeks)", 0.50, 1.00,
                          float(config.DATASETS[dataset_name]["threshold"]), 0.01,
                          help="Bu değerin üzerindeki eşleşmelerde hazır cevap döner, LLM çağrılmaz.")
    top_n = st.slider("LLM'e verilecek satır sayısı (n)", 1, 10, config.TOP_N)
    history_turns = st.slider("Geçmiş soru-cevap sayısı", 0, 5, config.HISTORY_TURNS)
    show_details = st.toggle("Arka plan detaylarını göster", value=True)

    if st.button("🧹 Sohbeti temizle", use_container_width=True):
        st.session_state.pop(f"chat::{dataset_name}", None)
        st.session_state.pop(f"hist::{dataset_name}", None)
        st.rerun()

bot = load_bot(dataset_name)
bot.llm = get_llm(provider, model, config.LLM_API_KEYS.get(provider))

chat_key, hist_key = f"chat::{dataset_name}", f"hist::{dataset_name}"
st.session_state.setdefault(chat_key, [])
st.session_state.setdefault(hist_key, [])
bot.history = st.session_state[hist_key]  # konuşma geçmişi oturuma özel

with st.sidebar:
    st.divider()
    st.caption(
        f"📚 {bot.stats['qa_pairs']} soru-cevap · {bot.stats['facts']} bilgi cümlesi · "
        f"{bot.stats['smalltalk']} sohbet çifti\n\n🧠 {bot.embedding_model.split('/')[-1]}"
    )

# ---------------------------------------------------------------------------
# Ana alan
# ---------------------------------------------------------------------------
st.title(f"🎓 {bot.bot_name}")
st.caption(f"{config.DATASETS[dataset_name]['domain'][:1].upper()}{config.DATASETS[dataset_name]['domain'][1:]} "
           "hakkında sorularınızı yanıtlayan RAG tabanlı sohbet botu.")

pending = None
if not st.session_state[chat_key]:
    st.markdown("**Örnek sorular:**")
    cols = st.columns(3)
    for i, ex in enumerate(config.DATASETS[dataset_name]["examples"]):
        if cols[i % 3].button(ex, key=f"ex{i}", use_container_width=True):
            pending = ex


def route_badge(meta: dict) -> str:
    r = meta["route"]
    if r == ROUTE_FAQ:
        text = f"📌 Hazır cevap · benzerlik {meta['qa_score']:.2f} ≥ {meta['threshold']:.2f} · LLM çağrılmadı"
    elif r == ROUTE_LLM:
        text = (f"🤖 LLM cevabı · en yakın soru {meta['qa_score']:.2f} < {meta['threshold']:.2f} · "
                f"{len(meta['contexts'])} bağlam satırı · {meta['history_used']} geçmiş soru-cevap")
    elif r == ROUTE_NO_ANSWER:
        text = "🚫 Veride bulunamadı · LLM cevap veremeyeceğini belirtti"
    else:
        text = "⚠️ Hata"
    return f'<span class="route route-{r}">{text} · {meta["seconds"]:.2f} sn</span>'


def render_assistant(content: str, meta: dict | None) -> None:
    st.markdown(content)
    if meta and show_details:
        st.markdown(route_badge(meta), unsafe_allow_html=True)
        with st.expander("Detaylar"):
            lang = {"tr": "Türkçe", "en": "İngilizce"}.get(meta.get("language", "tr"), "?")
            st.markdown(f"**Soru dili:** {lang}  \n"
                        f"**1. indeks – en yakın soru:** {meta['matched_question']}  \n"
                        f"**Benzerlik skoru:** `{meta['qa_score']:.3f}` (eşik `{meta['threshold']:.2f}`)")
            if meta["contexts"]:
                st.markdown(f"**2. indeks – LLM'e gönderilen en yakın {len(meta['contexts'])} satır:**")
                st.table({"skor": [f"{s:.3f}" for _, s in meta["contexts"]],
                          "satır": [t for t, _ in meta["contexts"]]})


for msg in st.session_state[chat_key]:
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🎓"):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant(msg["content"], msg.get("meta"))

question = st.chat_input("Sorunuzu yazın...") or pending
if question:
    st.session_state[chat_key].append({"role": "user", "content": question})
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Düşünüyorum..."):
            res = bot.ask(question, threshold=threshold, top_n=top_n, history_turns=history_turns)
        meta = {
            "route": res.route, "qa_score": res.qa_score, "threshold": threshold,
            "matched_question": res.matched_question, "contexts": res.contexts,
            "history_used": res.history_used, "seconds": res.seconds, "language": res.language,
        }
        render_assistant(res.answer, meta)
    st.session_state[chat_key].append({"role": "assistant", "content": res.answer, "meta": meta})
