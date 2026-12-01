"""app.py

Exact ChatGPT Dark UI clone (`#000000` background, left sidebar with New chat / Projects / Recents / User profile,
centered "Ready when you are." hero with rounded dark pill input bar, and 2-column Gemini/ChatGPT dark cards for RAG sources).
"""

import importlib
import html
import sys
import time
from pathlib import Path

src_path = Path(__file__).resolve().parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

import streamlit as st
import duckdb
import llm
import retrieve
importlib.reload(retrieve)
importlib.reload(llm)
from embed import get_embedder
from retrieve import get_index_and_docs, get_relevant_documents
from llm import generate_answer

st.set_page_config(page_title="ChatGPT", page_icon="❍", layout="wide", initial_sidebar_state="expanded")

# Custom CSS replicating the exact ChatGPT pitch-black UI from the screenshot
st.markdown(
    """
<style>
/* Hide default Streamlit top header, menu, footer */
header[data-testid="stHeader"] {
    background: transparent !important;
}
#MainMenu, footer {
    visibility: hidden;
}

/* Pitch black main background like the screenshot */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #000000 !important;
    color: #ececec !important;
}

/* Sidebar styling (#0a0a0a with subtle right border) */
section[data-testid="stSidebar"] {
    background-color: #080808 !important;
    border-right: 1px solid #1f1f1f !important;
    width: 260px !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 1rem !important;
}

/* Sidebar buttons looking like ChatGPT menu items */
section[data-testid="stSidebar"] button {
    background-color: transparent !important;
    border: none !important;
    color: #d4d4d4 !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 8px 12px !important;
    border-radius: 8px !important;
    font-size: 0.9rem !important;
    font-weight: 400 !important;
    margin-bottom: 2px !important;
    transition: background-color 0.15s ease !important;
}
section[data-testid="stSidebar"] button:hover {
    background-color: #1e1e1e !important;
    color: #ffffff !important;
}
/* Active "New chat" pill in sidebar */
section[data-testid="stSidebar"] button[kind="primary"] {
    background-color: #1f1f1f !important;
    color: #ffffff !important;
    font-weight: 500 !important;
}

.sidebar-section-label {
    font-size: 0.75rem;
    color: #737373;
    padding: 14px 12px 4px 12px;
    font-weight: 500;
}
.sidebar-nav-item {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 12px;
    color: #d4d4d4;
    font-size: 0.9rem;
    border-radius: 8px;
    cursor: pointer;
}
.sidebar-nav-item:hover {
    background-color: #1a1a1a;
}
.sidebar-brand {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0 12px 14px 12px;
    font-size: 1.05rem;
    font-weight: 600;
    color: #ffffff;
}
.sidebar-user-footer {
    margin-top: 18px;
    padding: 10px 12px;
    border-top: 1px solid #1a1a1a;
    display: flex;
    align-items: center;
    gap: 10px;
}
.user-avatar-circle {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background-color: #0d9488;
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    font-weight: 600;
}

/* Center hero ("Ready when you are.") */
.hero-wrapper {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    margin-top: 18vh;
    margin-bottom: 24px;
}
.hero-title {
    font-size: 2rem;
    font-weight: 500;
    color: #ffffff;
    letter-spacing: -0.02em;
    margin-bottom: 28px;
    text-align: center;
}

/* Style st.chat_input to look like the dark rounded ChatGPT pill */
[data-testid="stBottom"] {
    background-color: #000000 !important;
}
[data-testid="stChatInput"] {
    background-color: #212121 !important;
    border: 1px solid #303030 !important;
    border-radius: 28px !important;
    padding: 6px 14px !important;
    max-width: 760px !important;
    margin: 0 auto !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.6) !important;
}
[data-testid="stChatInput"] textarea {
    color: #ffffff !important;
    font-size: 0.98rem !important;
}
[data-testid="stChatInput"] button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border-radius: 50% !important;
}

/* Center form input for empty-state hero */
div[data-testid="stForm"] {
    background-color: #212121 !important;
    border: 1px solid #2f2f2f !important;
    border-radius: 32px !important;
    padding: 8px 18px !important;
    max-width: 740px !important;
    margin: 0 auto !important;
}
div[data-testid="stForm"] input[type="text"] {
    background-color: transparent !important;
    border: none !important;
    color: #ffffff !important;
    font-size: 1rem !important;
    box-shadow: none !important;
}
div[data-testid="stForm"] div[data-baseweb="input"] {
    background-color: transparent !important;
    border: none !important;
}
div[data-testid="stForm"] button[kind="primaryFormSubmit"] {
    background-color: #2563eb !important;
    color: white !important;
    border-radius: 999px !important;
    border: none !important;
    padding: 6px 16px !important;
    font-weight: 500 !important;
}

/* Source cards & Follow-up cards (2-column dark rounded cards) */
.gemini-section-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #d4d4d4;
    margin: 16px 0 10px 0;
}
.gemini-card-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
    margin-bottom: 14px;
}
@media (max-width: 768px) {
    .gemini-card-grid {
        grid-template-columns: 1fr;
    }
}
.gemini-source-card {
    background-color: #171717;
    border: 1px solid #262626;
    border-radius: 16px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: background-color 0.2s ease, border-color 0.2s ease;
}
.gemini-source-card:hover {
    background-color: #212121;
    border-color: #3f3f46;
}
.gemini-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    font-size: 0.84rem;
    color: #93c5fd;
    font-weight: 600;
}
.gemini-card-badge {
    background-color: #1e3a8a;
    color: #dbeafe;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.76rem;
    font-weight: 600;
}
.gemini-card-body {
    color: #e5e5e5;
    font-size: 0.87rem;
    line-height: 1.45;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
    margin-bottom: 10px;
}
.gemini-card-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: #737373;
    font-size: 0.78rem;
}

/* Follow-up suggestion cards in main area */
[data-testid="stMain"] div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
    background-color: #171717 !important;
    border: 1px solid #262626 !important;
    border-radius: 16px !important;
    padding: 14px 18px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    color: #e5e5e5 !important;
    min-height: 74px !important;
    transition: background-color 0.2s ease, border-color 0.2s ease !important;
}
[data-testid="stMain"] div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
    background-color: #222222 !important;
    border-color: #404040 !important;
}

/* Constrain chat column width like ChatGPT */
.block-container {
    max-width: 860px !important;
    padding-top: 2rem !important;
}
</style>
""",
    unsafe_allow_html=True,
)

DB_PATH = src_path.parent / "data" / "uzbek_corpus.duckdb"


@st.cache_resource(show_spinner=False)
def init_rag_resources():
    embedder = get_embedder()
    index, docs = get_index_and_docs()
    total_db_rows = 0
    if DB_PATH.exists():
        con = duckdb.connect(str(DB_PATH), read_only=True)
        total_db_rows = con.execute("SELECT count(*) FROM corpus").fetchone()[0]
        con.close()
    return embedder, index, docs, total_db_rows


try:
    _, faiss_index, all_chunks, total_corpus_rows = init_rag_resources()
except FileNotFoundError:
    st.error("FAISS indeksi topilmadi. Iltimos, `python build_index.py` buyrug'ini ishga tushiring.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "recents" not in st.session_state:
    st.session_state.recents = [
        "Rammstein guruhi haqida",
        "Monopoliya atamasi va ma'nosi",
        "Davlat tili (rasmiy til) nima?",
        "Fitofaglar haqida ma'lumot",
    ]


def render_source_cards(docs_list):
    """Render top retrieved chunks as 2-column dark rounded cards."""
    if not docs_list:
        return
    parts = ['<div class="gemini-section-title">📄 Manba bo\'laklar (uzbek-language-dataset):</div><div class="gemini-card-grid">']
    for i, d in enumerate(docs_list[:4], 1):
        snippet = html.escape(d["content"].replace("\n", " ").strip()[:210])
        source = html.escape(str(d["source"]))
        chunk = d["chunk"]
        conf = d["conf"]
        cos = d["cos"]
        card = (
            f'<div class="gemini-source-card">'
            f'<div><div class="gemini-card-header">'
            f'<span>#{i} · {source} (ID #{chunk})</span>'
            f'<span class="gemini-card-badge">🎯 {conf:.1f}%</span>'
            f'</div><div class="gemini-card-body">{snippet}...</div></div>'
            f'<div class="gemini-card-footer"><span>↪ Cosine: {cos:.1f}%</span><span>oscar_community</span></div>'
            f'</div>'
        )
        parts.append(card)
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def get_followup_suggestions(last_question: str):
    pool = [
        "Rammstein guruhi qachon tashkil topgan va ularning musiqiy yo'nalishi qanday ataladi?",
        "Monopoliya atamasining kelib chiqishi va iqtisodiy ma'nosi nima?",
        "Davlat tili (rasmiy til) deb nimaga aytiladi?",
        "Fitofaglar nima va ular o'simlikning qaysi qismlari bilan oziqlanadi?",
    ]
    chosen = [p for p in pool if p.lower() != last_question.lower()]
    return chosen[:2]


# ==================== LEFT SIDEBAR (Exact ChatGPT layout) ====================
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><span>ChatGPT</span><span style="color:#8e8e8e;font-size:0.9rem;">🔍 &nbsp; ◫</span></div>',
        unsafe_allow_html=True,
    )

    if st.button("📝  New chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown(
        """
        <div class="sidebar-nav-item">🖼️ &nbsp; Images</div>
        <div class="sidebar-nav-item">🕒 &nbsp; Scheduled</div>
        <div class="sidebar-nav-item">📚 &nbsp; Library <span style="margin-left:auto;font-size:0.72rem;color:#6b7280;">250K</span></div>
        <div class="sidebar-nav-item">🌀 &nbsp; Plugins <span style="margin-left:auto;font-size:0.72rem;color:#10b981;">Fine-Tuned</span></div>
        <div class="sidebar-nav-item">••• &nbsp; Explore</div>
        <div class="sidebar-section-label">Projects</div>
        <div class="sidebar-nav-item">📁 &nbsp; uzbek-language-dataset</div>
        <div class="sidebar-nav-item">📁 &nbsp; uzbek-rag-embedder (FT)</div>
        <div class="sidebar-nav-item">📁 &nbsp; uzbek_llm_finetune.jsonl</div>
        <div class="sidebar-section-label">Recents</div>
        """,
        unsafe_allow_html=True,
    )

    recent_prompts_map = {
        "Rammstein guruhi haqida": "Rammstein guruhi qachon tashkil topgan va ularning musiqiy yo'nalishi qanday ataladi?",
        "Monopoliya atamasi va ma'nosi": "Monopoliya atamasining kelib chiqishi va iqtisodiy ma'nosi nima?",
        "Davlat tili (rasmiy til) nima?": "Davlat tili (rasmiy til) deb nimaga aytiladi?",
        "Fitofaglar haqida ma'lumot": "Fitofaglar nima va ular o'simlikning qaysi qismlari bilan oziqlanadi?",
    }
    for r_idx, r_title in enumerate(st.session_state.recents[:6]):
        if st.button(r_title, key=f"recent_{r_idx}", use_container_width=True):
            st.session_state.pending_prompt = recent_prompts_map.get(r_title, r_title)
            st.rerun()

    st.markdown(
        f"""
        <div class="sidebar-user-footer">
            <div class="user-avatar-circle">AZ</div>
            <div style="line-height:1.2;">
                <div style="font-size:0.85rem;color:#ffffff;font-weight:500;">yusufjon</div>
                <div style="font-size:0.72rem;color:#737373;">RAG · {total_corpus_rows:,} docs</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================== MAIN AREA ====================
if not st.session_state.messages and not st.session_state.pending_prompt:
    # Exact centered "Ready when you are." hero from screenshot
    st.markdown(
        """
        <div class="hero-wrapper">
            <div class="hero-title">Ready when you are.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("hero_chat_form", clear_on_submit=True):
        c_plus, c_input, c_think, c_send = st.columns([0.6, 7.2, 1.4, 0.8])
        with c_plus:
            st.markdown("<div style='padding-top:8px;color:#9ca3af;font-size:1.3rem;text-align:center;'>＋</div>", unsafe_allow_html=True)
        with c_input:
            hero_query = st.text_input("Ask ChatGPT", placeholder="Ask ChatGPT", label_visibility="collapsed")
        with c_think:
            st.markdown("<div style='padding-top:10px;color:#9ca3af;font-size:0.85rem;text-align:right;'>🌐 Think &nbsp; 🎤</div>", unsafe_allow_html=True)
        with c_send:
            submitted = st.form_submit_button("↑", type="primary")
        if submitted and hero_query.strip():
            st.session_state.pending_prompt = hero_query.strip()
            if hero_query.strip()[:32] not in st.session_state.recents:
                st.session_state.recents.insert(0, hero_query.strip()[:32])
            st.rerun()

    st.markdown('<div class="gemini-section-title" style="max-width:740px;margin:28px auto 10px auto;">O\'rganishni davom ettirish uchun yo\'nalishlar:</div>', unsafe_allow_html=True)
    starters = [
        "Rammstein guruhi qachon tashkil topgan va ularning musiqiy yo'nalishi qanday ataladi?",
        "Monopoliya atamasining kelib chiqishi va iqtisodiy ma'nosi nima?",
    ]
    sc1, sc2 = st.columns(2)
    if sc1.button(f"{starters[0]}\n\n↪", key="hero_card_0", use_container_width=True):
        st.session_state.pending_prompt = starters[0]
        st.rerun()
    if sc2.button(f"{starters[1]}\n\n↪", key="hero_card_1", use_container_width=True):
        st.session_state.pending_prompt = starters[1]
        st.rerun()

else:
    # Render active conversation
    for m_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "✨"):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "metrics" in msg:
                m = msg["metrics"]
                st.caption(
                    f"🎯 Aniqlik: **{m['top_conf']:.2f}%**  |  📐 Cosine: **{m['raw_cos']:.2f}%**  |  "
                    f"⚡ Vaqt: **{m['total_time']:.2f}s** *(Qidiruv: {m['t_search_ms']:.0f}ms · LLM: {m['t_llm']:.2f}s)*"
                )
                render_source_cards(m["docs"])

                if m_idx == len(st.session_state.messages) - 1 and m.get("followups"):
                    st.markdown('<div class="gemini-section-title">O\'rganishni davom ettirish uchun yo\'nalishlar:</div>', unsafe_allow_html=True)
                    f_cols = st.columns(2)
                    for f_i, f_text in enumerate(m["followups"]):
                        if f_cols[f_i].button(f"{f_text}\n\n↪", key=f"followup_{m_idx}_{f_i}", use_container_width=True):
                            st.session_state.pending_prompt = f_text
                            st.rerun()

    bottom_input = st.chat_input("Ask ChatGPT")
    prompt_to_run = bottom_input or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt_to_run:
        if prompt_to_run[:32] not in st.session_state.recents:
            st.session_state.recents.insert(0, prompt_to_run[:32])
        st.session_state.messages.append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant", avatar="✨"):
            t0 = time.perf_counter()
            docs = get_relevant_documents(prompt_to_run, top_k=4)
            t_search = time.perf_counter() - t0

            recent_history = "\n".join(
                f"{'Foydalanuvchi' if m['role'] == 'user' else 'Yordamchi'}: {m['content']}"
                for m in st.session_state.messages[-5:-1]
            )

            t1 = time.perf_counter()
            with st.spinner("Thinking..."):
                answer = generate_answer(prompt_to_run, docs, history=recent_history)
            t_llm = time.perf_counter() - t1
            total_time = time.perf_counter() - t0

            def _stream_text(text: str):
                words = text.split(" ")
                for i, w in enumerate(words):
                    yield w + (" " if i < len(words) - 1 else "")
                    time.sleep(0.01)

            st.write_stream(_stream_text(answer))

            top_conf = docs[0].metadata.get("confidence", 0) if docs else 0
            raw_cos = docs[0].metadata.get("cosine", 0) if docs else 0

            st.caption(
                f"🎯 Aniqlik: **{top_conf:.2f}%**  |  📐 Cosine: **{raw_cos:.2f}%**  |  "
                f"⚡ Vaqt: **{total_time:.2f}s** *(Qidiruv: {t_search*1000:.0f}ms · LLM: {t_llm:.2f}s)*"
            )

            serialized_docs = [
                {
                    "source": d.metadata.get("source", "uzbek-language-dataset"),
                    "chunk": d.metadata.get("chunk", 1),
                    "conf": d.metadata.get("confidence", 0),
                    "cos": d.metadata.get("cosine", 0),
                    "content": d.page_content.strip(),
                }
                for d in docs
            ]
            render_source_cards(serialized_docs)

            followups = get_followup_suggestions(prompt_to_run)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "metrics": {
                        "top_conf": top_conf,
                        "raw_cos": raw_cos,
                        "total_time": total_time,
                        "t_search_ms": t_search * 1000,
                        "t_llm": t_llm,
                        "docs": serialized_docs,
                        "followups": followups,
                    },
                }
            )
            st.rerun()
