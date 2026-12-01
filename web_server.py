"""web_server.py

LexAI Uzbekistan FastAPI Backend + Modern Light-Themed React & Tailwind CSS Single-Page App
serving the Fine-Tuned RAG System over:
1. `sukhrobnurali/uzbek-legal-corpus-v1` (Uzbekistan Constitution, Codes & Laws)
2. `Alii2004/lexuz-legislation` (In-force Lex.uz Laws, Decrees & Resolutions)
"""

import json
import sys
import time
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn
import duckdb

ROOT_DIR = Path(__file__).resolve().parent
src_path = ROOT_DIR / "src"
sys.path.insert(0, str(src_path))

from embed import get_embedder, get_active_model_name
from retrieve import get_index_and_docs, get_relevant_documents, retrieve_for_reverification
from llm import generate_answer_with_followups, reverify_and_correct_answer, stream_answer_chunks

app = FastAPI(title="LexAI Uzbekistan v3.0 — Legal Corpus & Lex.uz Legislation")

DB_PATH = ROOT_DIR / "data" / "lexai_uzbekistan.duckdb"
FEEDBACK_PATH = ROOT_DIR / "data" / "lexai_verified_feedback.jsonl"
HTML_PATH = ROOT_DIR / "src" / "index.html"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    history: Optional[List[ChatMessage]] = []
    top_k: int = 4
    use_llm: bool = True


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    verdict: str  # "haqiqat" or "nohaq"
    rating: int = 5  # 1..5
    reason: Optional[str] = ""


@app.on_event("startup")
def startup_load():
    get_embedder()
    get_index_and_docs()


@app.get("/api/stats")
def get_stats():
    _, index, docs = get_embedder(), *get_index_and_docs()
    corpus_rows = len(docs)
    sample_starters = []
    if DB_PATH.exists():
        try:
            con = duckdb.connect(str(DB_PATH), read_only=True)
            corpus_rows = con.execute("SELECT count(*) FROM legal_corpus").fetchone()[0]
            rows = con.execute(
                """
                SELECT doc_title, article_number, article_title, raw_body
                FROM legal_corpus
                WHERE dataset_source = 'sukhrobnurali/uzbek-legal-corpus-v1'
                  AND length(article_title) BETWEEN 10 AND 55
                ORDER BY id
                LIMIT 4
                """
            ).fetchall()
            con.close()
            for doc_title, art_num, art_title, raw_body in rows:
                sample_starters.append(
                    {
                        "title": f"{art_num}-modda · {art_title}",
                        "subtitle": f"{doc_title[:50]} — {raw_body[:45].strip()}...",
                        "prompt": f"{doc_title} {art_num}-modda ({art_title}) haqida batafsil ma'lumot ber",
                    }
                )
        except Exception:
            pass
    return {
        "model_badge": "LexAI v3.0 — Legal Corpus + Lex.uz",
        "embedder": get_active_model_name(),
        "corpus_rows": corpus_rows,
        "faiss_vectors": len(docs),
        "dim": index.d,
        "starters": sample_starters,
    }


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    t0 = time.perf_counter()
    docs = get_relevant_documents(req.question, top_k=req.top_k)
    t_search = time.perf_counter() - t0

    recent_hist = "\n".join(
        f"{'Foydalanuvchi' if m.role == 'user' else 'LexAI'}: {m.content[:160]}"
        for m in (req.history or [])[-2:]
    )

    t1 = time.perf_counter()
    answer, dynamic_followups = generate_answer_with_followups(
        req.question, docs, history=recent_hist, use_llm=req.use_llm
    )
    t_llm = time.perf_counter() - t1
    total_time = time.perf_counter() - t0

    top_conf = docs[0].metadata.get("confidence", 0.0) if docs else 0.0
    raw_cos = docs[0].metadata.get("cosine", 0.0) if docs else 0.0
    top_maxsim = docs[0].metadata.get("maxsim", 0.0) if docs else 0.0
    top_bm25 = docs[0].metadata.get("bm25", 0.0) if docs else 0.0
    top_rrf = docs[0].metadata.get("rrf", 0.0) if docs else 0.0

    serialized_docs = [
        {
            "source": d.metadata.get("source", "uzbek-legal-corpus-v1"),
            "chunk": d.metadata.get("chunk", d.metadata.get("modda", "Modda")),
            "bob": d.metadata.get("bob", d.metadata.get("doc_title", "Lex.uz")),
            "url": d.metadata.get("source_url", "https://lex.uz"),
            "conf": d.metadata.get("confidence", 0.0),
            "cos": d.metadata.get("cosine", 0.0),
            "maxsim": d.metadata.get("maxsim", 0.0),
            "bm25": d.metadata.get("bm25", 0.0),
            "rrf": d.metadata.get("rrf", 0.0),
            "content": d.metadata.get("raw_body", d.page_content).strip(),
        }
        for d in docs
    ]

    return {
        "answer": answer,
        "metrics": {
            "top_conf": round(top_conf, 2),
            "raw_cos": round(raw_cos, 2),
            "maxsim": round(top_maxsim, 2),
            "bm25": round(top_bm25, 2),
            "rrf": round(top_rrf, 4),
            "total_time": round(total_time, 2),
            "t_search_ms": round(t_search * 1000, 1),
            "t_llm": round(t_llm, 2),
        }
        if docs
        else {
            "top_conf": None,
            "raw_cos": None,
            "maxsim": None,
            "bm25": None,
            "rrf": None,
            "total_time": round(total_time, 2),
            "t_search_ms": round(t_search * 1000, 1),
            "t_llm": round(t_llm, 2),
        },
        "docs": serialized_docs,
        "followups": dynamic_followups,
    }


@app.post("/api/chat/stream")
def chat_stream_endpoint(req: ChatRequest):
    docs = get_relevant_documents(req.question, top_k=req.top_k)
    recent_hist = "\n".join(
        f"{'Foydalanuvchi' if m.role == 'user' else 'LexAI'}: {m.content[:160]}"
        for m in (req.history or [])[-2:]
    )

    def event_stream():
        for chunk in stream_answer_chunks(req.question, docs, history=recent_hist, use_llm=req.use_llm):
            yield f"data: {json.dumps({'chunk': chunk}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/feedback")
def feedback_endpoint(req: FeedbackRequest):
    """RLHF / Fact-Checking Endpoint:
    - If verdict == 'haqiqat' (and rating >= 3): logs positive verified QA pair.
    - If verdict == 'nohaq' or rating <= 2: performs deep expanded retrieval (top_k=6)
      and runs Self-Reflection Critic LLM (`reverify_and_correct_answer`) to produce a corrected answer!
    """
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    needs_reverify = req.verdict == "nohaq" or req.rating <= 2

    if not needs_reverify:
        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "verdict": "haqiqat",
            "rating": req.rating,
            "question": req.question,
            "verified_answer": req.answer,
        }
        with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {
            "status": "verified",
            "rating": req.rating,
            "message": f"✅ Tasdiqlandi: Haqiqat ({req.rating}/5 ★)",
        }

    # Deep re-verification & self-correction
    expanded_docs = retrieve_for_reverification(req.question, k=6)
    corrected = reverify_and_correct_answer(
        question=req.question,
        rejected_answer=req.answer,
        context_docs=expanded_docs,
        rating=req.rating,
        reason=req.reason or "",
    )
    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "verdict": "haqiqatga_togri_kelmaydi",
        "rating": req.rating,
        "reason": req.reason,
        "question": req.question,
        "rejected_answer": req.answer,
        "corrected_answer": corrected,
    }
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {
        "status": "reverified",
        "rating": req.rating,
        "corrected_answer": corrected,
        "message": "🔄 Qayta tekshirildi va kengaytirilgan qonun moddalari asosida tuzatildi!",
    }


@app.get("/", response_class=HTMLResponse)
def serve_spa():
    return HTML_PATH.read_text(encoding="utf-8")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8501)
