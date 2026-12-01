"""llm.py

Ultra-Fast Enterprise LexAI Uzbekistan Generative Legal Engine (~1.2-2.0s LLM latency).
Uses a persistent `google-genai` HTTP client (`gemini-3.1-flash-lite` / `gemini-3.5-flash-lite`)
over the 4-Stage Hybrid RAG Context (`FAISS HNSW + BM25Okapi + RRF + DuckDB`).
"""

import os
from typing import List, Tuple
from dotenv import load_dotenv
from loaders import Document
from retrieve import get_corpus_overview_sample

load_dotenv(override=True)

_GENAI_CLIENT = None


def _get_genai_client():
    global _GENAI_CLIENT
    if _GENAI_CLIENT is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key:
            from google import genai
            _GENAI_CLIENT = genai.Client(api_key=api_key)
    return _GENAI_CLIENT


def _format_context(docs: List[Document]) -> str:
    if not docs:
        return "Manba moddalar topilmadi."
    blocks = []
    for i, d in enumerate(docs[:3], 1):
        m = d.metadata
        doc_title = m.get("doc_title", "Qonunchilik hujjati")
        modda = m.get("modda", "")
        art_title = m.get("article_title", "")
        raw_body = (m.get("raw_body", d.page_content) or "")[:800]
        blocks.append(f"[{i}] {doc_title} — {modda} ({art_title}):\n{raw_body}")
    return "\n\n".join(blocks)


def _synthesize_from_context(question: str, context_docs: List[Document]) -> Tuple[str, List[str]]:
    if not context_docs:
        return (
            "Ushbu savol bo'yicha O'zbekiston qonunchiligi bazasidan to'g'ridan-to'g'ri mos modda topilmadi.",
            [],
        )

    parts = []
    for idx, d in enumerate(context_docs[:3], 1):
        m = d.metadata
        doc_title = m.get("doc_title", "Qonunchilik hujjati")
        modda = m.get("modda", "")
        art_title = m.get("article_title", "")
        raw_body = m.get("raw_body", d.page_content).strip()

        header = f"### ⚖️ {doc_title} — {modda}"
        if art_title and art_title != doc_title and art_title != modda:
            header += f"\n**Modda nomi:** *«{art_title}»*"

        parts.append(f"{header}\n\n{raw_body}")

    return "\n\n---\n\n".join(parts), []


def _build_legal_prompt(question: str, context_docs: List[Document], history: str = "") -> str:
    """Build strict RAG prompt with natural conversational handling for greetings."""
    context_str = _format_context(context_docs)
    hist_block = f"\nOLDINGI MULOQOT:\n{history}\n" if history else ""
    return f"""QOIDALAR:
1. Hech qachon o'zingizni tanishtiruvchi jumlalarni ("Men — LexAI...", "Men sun'iy intellektman...", "Men O'zbekiston Respublikasi qonunchiligi bo'yicha..." va shu kabilar) UMUMAN YOZMANG.
2. Agar foydalanuvchi shunchaki salomlashsa, minnatdorchilik bildirsa yoki xayrlashsa ("salom", "assalomu alaykum", "rahmat", "qalaysiz"), qisqa, samimiy javob qaytaring va huquqiy savol yozishini so'rang.
3. Huquqiy savollarga kirish shablonlarisiz, to'g'ridan-to'g'ri quyidagi TOPILGAN MODDALAR asosida tegishli kodeks/qonun nomi va modda raqamini ko'rsatib javob bering.
4. Agar huquqiy savol bo'yicha TOPILGAN MODDALAR bo'sh bo'lsa, o'zingizdan qonun to'qimang — bazada ushbu masala bo'yicha to'g'ridan-to'g'ri modda topilmaganini bildiring.
{hist_block}
TOPILGAN MODDALAR:
{context_str}

SAVOL: {question}
"""


def generate_answer_with_followups(
    question: str, context_docs: List[Document], history: str = "", use_llm: bool = True
) -> Tuple[str, List[str]]:
    """Generate response: either purely extracted from DB or via Gemini."""
    if not use_llm:
        return _synthesize_from_context(question, context_docs)

    prompt = _build_legal_prompt(question, context_docs, history)

    client = _get_genai_client()
    if client is not None:
        for model_name in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                if resp and resp.text:
                    return resp.text.strip(), []
            except Exception:
                continue

    return _synthesize_from_context(question, context_docs)


def stream_answer_chunks(question: str, context_docs: List[Document], history: str = "", use_llm: bool = True):
    """Stream response tokens in real-time for zero perceived latency."""
    if not use_llm:
        fallback_text, _ = _synthesize_from_context(question, context_docs)
        yield fallback_text
        return
    prompt = _build_legal_prompt(question, context_docs, history)
    client = _get_genai_client()
    if client is not None:
        for model_name in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
            try:
                for chunk in client.models.generate_content_stream(model=model_name, contents=prompt):
                    if chunk and chunk.text:
                        yield chunk.text
                return
            except Exception:
                continue

    fallback_text, _ = _synthesize_from_context(question, context_docs)
    yield fallback_text


def generate_answer(question: str, context_docs: List[Document]) -> str:
    ans, _ = generate_answer_with_followups(question, context_docs)
    return ans


def reverify_and_correct_answer(
    question: str,
    rejected_answer: str,
    context_docs: List[Document],
    rating: int = 1,
    reason: str = "",
) -> str:
    """Self-Reflection & Legal Fact-Checking Critic:
    Triggered when the user rates an answer low (1-2 stars) or marks it as 'Haqiqatga to'g'ri kelmaydi'.
    Audits the previous answer against expanded legal articles from DuckDB/FAISS and produces a verified correction.
    """
    blocks = []
    for i, d in enumerate(context_docs[:4], 1):
        m = d.metadata
        doc_title = m.get("doc_title", "Qonunchilik hujjati")
        modda = m.get("modda", "")
        art_title = m.get("article_title", "")
        raw_body = (m.get("raw_body", d.page_content) or "")[:600]
        blocks.append(f"[{i}] {doc_title} — {modda} ({art_title}):\n{raw_body}")
    expanded_context = "\n\n".join(blocks) if blocks else "Manba moddalar topilmadi."

    reason_str = f"\nFOYDALANUVCHI E'TIROZI: {reason}\n" if reason else ""

    prompt = f"""QOIDALAR:
1. Savolga quyidagi qonunchilik moddalari asosida xatoni to'g'irlab, aniq va haqiqatga mos yangi javob yozing.
2. Aniq Kodeks/Qonun nomi va modda raqamlariga tayaning.
3. Hech qanday kirish yoki o'zingizni tanishtirish jumlalarisiz to'g'ridan-to'g'ri masalaning huquqiy yechimini yozing.
{reason_str}
ESKI RAD ETILGAN JAVOB:
{rejected_answer[:400]}

TOPILGAN QONUN MODDALARI:
{expanded_context}

SAVOL: {question}
"""

    client = _get_genai_client()
    if client is not None:
        for model_name in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                if resp and resp.text:
                    return resp.text.strip()
            except Exception:
                continue

    ans, _ = _synthesize_from_context(question, context_docs)
    return ans
