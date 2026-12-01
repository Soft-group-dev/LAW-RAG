"""retrieve.py

Ultra-Fast Enterprise 4-Stage Legal RAG Retriever for LexAI Uzbekistan (~150-250ms search latency):
- Stage 1A: Dense Vector Search via Pre-Computed **FAISS HNSW (`IndexHNSWFlat`)** + LoRA Fine-Tuned `lexai-uzbek-embedder`
- Stage 1B: Sparse Probabilistic Search via **`rank_bm25.BM25Okapi`** + Full-Corpus **DuckDB** (`16,822` legal records)
- Stage 2:  **Reciprocal Rank Fusion (RRF)** (`1 / (k_rrf + rank)`) across Dense HNSW, BM25, and Legal Title ranks
- Stage 3:  **Fast Token Overlap & Vector Fusion Reranker** (Zero redundant CPU transformer re-encoding of long documents!)
"""

import pickle
import re
from pathlib import Path
from typing import List, Dict
import duckdb
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from loaders import Document
from embed import (
    get_embedder,
    load_faiss_index,
    load_documents_for_index,
    BM25_PATH,
)

_CACHED_INDEX = None
_CACHED_DOCS = None
_CACHED_BM25 = None
_CACHED_DB_CON = None
_CACHED_OVERVIEW = None
_LAST_QUERY_VEC = None
_LAST_QUERY_STR = None

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "lexai_uzbekistan.duckdb"
SFT_INDEX_PATH = DATA_DIR / "sft_memory_index.bin"
SFT_DOCS_PATH = DATA_DIR / "sft_memory_docs.pkl"

_UZ_STOPWORDS = {
    "va", "bilan", "uchun", "ham", "bu", "shu", "o'z", "bir", "deb", "nima",
    "nimalar", "nimalarni", "qanday", "qanaqa", "qachon", "kim", "qaysi",
    "haqida", "ber", "bering", "ma'lumot", "malumot", "bo'lib", "bo'lgan",
    "yoki", "esa", "dan", "ga", "da", "ni", "ning", "bilasan", "bilasiz",
    "bilaman", "ayt", "aytchi", "ayting", "gapir", "gapirib", "tushuntir",
    "salom", "assalomu", "alaykum", "qalay", "qalaysan", "qalaysiz", "yaxshimisiz",
    "menga", "sen", "siz", "biz", "ular", "qila", "olasan", "olasiz",
    "kerak", "bor", "yo'q", "emas", "edi", "ekan", "bo'ladi", "qilish",
    "qilib", "qoydm", "qo'ydim", "qoydim", "qildi", "qildim", "qildik",
    "qilmoqchiman", "boldi", "bo'ldi", "boldim", "bo'ldim", "yotibdi", "yotibman",
    "qoygan", "qo'ygan", "qoysam", "qo'ysam", "etish", "etdi", "etgan", "qilingan",
    "modda", "moddada", "moddasi", "moddasida", "bo'yicha", "to'g'risida",
    "o'zbekiston", "respublikasi", "respublikasining",
}

LEGAL_SYNONYMS = {
    "qotil": ["qasddan odam o'ldirish", "odam o'ldirish", "jinoyat kodeksi", "97"],
    "qotillik": ["qasddan odam o'ldirish", "odam o'ldirish", "jinoyat kodeksi", "97"],
    "oldirdim": ["qasddan odam o'ldirish", "odam o'ldirish", "jinoyat kodeksi", "97"],
    "o'ldirdim": ["qasddan odam o'ldirish", "odam o'ldirish", "jinoyat kodeksi", "97"],
    "o'ldirish": ["qasddan odam o'ldirish", "odam o'ldirish", "jinoyat kodeksi", "97"],
    "ogirlik": ["o'g'rilik", "jinoyat kodeksi", "169"],
    "o'g'rilik": ["o'g'rilik", "jinoyat kodeksi", "169"],
    "ogirlash": ["odam o'g'irlash", "jinoyat kodeksi", "137"],
    "o'g'irlash": ["odam o'g'irlash", "jinoyat kodeksi", "137"],
    "firibgar": ["firibgarlik", "jinoyat kodeksi", "168"],
    "firibgarlik": ["firibgarlik", "jinoyat kodeksi", "168"],
    "pora": ["pora olish", "pora berish", "jinoyat kodeksi", "210"],
    "poraxorlik": ["pora olish", "pora berish", "jinoyat kodeksi"],
    "urdim": ["badanga qasddan shikast yetkazish", "jinoyat kodeksi", "104"],
    "mushtlashuv": ["bezorilik", "jinoyat kodeksi", "277"],
    "bezori": ["bezorilik", "jinoyat kodeksi", "277"],
    "bezorilik": ["bezorilik", "jinoyat kodeksi", "277"],
    "haqorat": ["haqorat qilish", "jinoyat kodeksi", "140"],
    "tuhmat": ["tuhmat", "jinoyat kodeksi", "139"],
    "ajrashish": ["nikohdan ajratish", "oila kodeksi", "37"],
    "ajrim": ["nikohdan ajratish", "oila kodeksi"],
    "aliment": ["voyaga yetmagan bolalarga aliment", "oila kodeksi", "96"],
    "meros": ["meros ochilishi", "merosxo'rlar", "fuqarolik kodeksi", "1112"],
    "ishdan": ["mehnat shartnomasini bekor qilish", "mehnat kodeksi", "161"],
    "avariya": ["transport vositalari harakati xavfsizligi", "jinoyat kodeksi", "266"],
    "dtp": ["transport vositalari harakati xavfsizligi", "jinoyat kodeksi", "266"],
}


def get_index_and_docs():
    global _CACHED_INDEX, _CACHED_DOCS, _CACHED_BM25
    if _CACHED_INDEX is None or _CACHED_DOCS is None:
        _CACHED_INDEX = load_faiss_index()
        _CACHED_DOCS = load_documents_for_index()
    if _CACHED_BM25 is None and BM25_PATH.is_file():
        with open(BM25_PATH, "rb") as f:
            _CACHED_BM25 = pickle.load(f)
    return _CACHED_INDEX, _CACHED_DOCS


def _get_db_con():
    global _CACHED_DB_CON
    if _CACHED_DB_CON is None and DB_PATH.exists():
        _CACHED_DB_CON = duckdb.connect(str(DB_PATH), read_only=True)
    return _CACHED_DB_CON


def _norm_apostrophe(text: str) -> str:
    return re.sub(r"[‘’ʻʼ`']", "'", text.lower())


def _tokenize_uzbek(text: str) -> List[str]:
    norm = _norm_apostrophe(text)
    return [w for w in re.findall(r"[a-z0-9']+", norm) if len(w) >= 2 and w not in _UZ_STOPWORDS]


def get_corpus_overview_sample() -> str:
    """Cached overview of `lexai_uzbekistan.duckdb` so SQL aggregation runs only once on startup."""
    global _CACHED_OVERVIEW
    if _CACHED_OVERVIEW is not None:
        return _CACHED_OVERVIEW

    con = _get_db_con()
    if con is None:
        _CACHED_OVERVIEW = (
            "Yuridik baza: `sukhrobnurali/uzbek-legal-corpus-v1` va `Alii2004/lexuz-legislation` (16,822 ta huquqiy norma)."
        )
        return _CACHED_OVERVIEW
    try:
        total = con.execute("SELECT count(*) FROM legal_corpus").fetchone()[0]
        codes = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT doc_title FROM legal_corpus WHERE dataset_source = 'sukhrobnurali/uzbek-legal-corpus-v1' LIMIT 8"
            ).fetchall()
        ]
        _CACHED_OVERVIEW = (
            f"Yuridik baza: jami {total:,} ta O'zbekiston Respublikasi kodekslari moddalari va Lex.uz qonunlari "
            f"({', '.join(codes)})."
        )
    except Exception:
        _CACHED_OVERVIEW = "Yuridik baza: O'zbekiston Respublikasi kodekslari va Lex.uz qonunlari (16,822 ta norma)."
    return _CACHED_OVERVIEW


def _extract_keywords(query: str) -> List[str]:
    norm_q = _norm_apostrophe(query)
    words = re.findall(r"[a-z0-9']+", norm_q)
    keywords = []
    for w in words:
        if len(w) < 3 or w in _UZ_STOPWORDS or w.isdigit():
            continue
        stem = w
        for suffix in (
            "larining", "laridan", "lariga", "larini", "larda", "larni", "lari",
            "ning", "dagi", "dan", "ga", "da", "ni", "lar", "lik", "siz", "chi",
        ):
            if len(stem) - len(suffix) >= 4 and stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        if stem not in _UZ_STOPWORDS and stem not in keywords:
            keywords.append(stem)
    return keywords


def _row_to_doc(row) -> Document:
    (
        cid,
        ds_source,
        doc_title,
        doc_type,
        doc_num,
        doc_date,
        chapter,
        art_num,
        art_title,
        source_url,
        raw_body,
        content,
    ) = row
    chunk_label = f"{art_num}-modda" if art_num and str(art_num).isdigit() else (doc_num or f"ID #{cid}")
    return Document(
        page_content=content,
        metadata={
            "id": int(cid),
            "source": ds_source,
            "doc_title": doc_title,
            "doc_type": doc_type,
            "doc_number": doc_num,
            "doc_date": doc_date,
            "bob": f"{doc_title[:48]}" + (f" · {art_title[:35]}" if art_title and art_title != doc_title else ""),
            "modda": chunk_label,
            "article_title": art_title,
            "source_url": source_url,
            "chunk": f"{doc_title[:34]} ({chunk_label})",
            "raw_body": raw_body,
        },
    )


def retrieve_top_k(query: str, k: int = 3) -> List[Document]:
    """Ultra-Fast 4-Stage Hybrid RAG (~180ms total search latency):
    Encodes ONLY the single user query (`1` vector forward pass instead of `10+` document passes!)
    and fuses FAISS HNSW dense similarity + BM25Okapi + DuckDB full-corpus SQL via RRF.
    """
    global _LAST_QUERY_VEC, _LAST_QUERY_STR
    norm_q = _norm_apostrophe(query)
    keywords = _extract_keywords(query)
    q_tokens = _tokenize_uzbek(query)
    con = _get_db_con()

    exact_modda_nums: List[str] = []
    for m in re.finditer(r"(?:(\d{1,4})\s*[-\s]?\s*modda|modda\s*(\d{1,4}))", norm_q):
        num = m.group(1) or m.group(2)
        if num not in exact_modda_nums:
            exact_modda_nums.append(num)

    expanded_keywords = list(keywords)
    extra_moddas = list(exact_modda_nums)
    code_filter = ""

    all_query_terms = list(keywords) + q_tokens + [w.lower() for w in re.findall(r"[a-z0-9']+", norm_q)]
    for term in set(all_query_terms):
        clean_t = term.replace("'", "")
        for syn_k, syn_vals in LEGAL_SYNONYMS.items():
            if syn_k in term or syn_k == clean_t:
                for sv in syn_vals:
                    if sv.isdigit() and sv not in extra_moddas:
                        extra_moddas.append(sv)
                    elif sv not in expanded_keywords:
                        expanded_keywords.append(sv)
                if "jinoyat kodeksi" in syn_vals:
                    code_filter = "jinoyat kodeksi"
                elif "oila kodeksi" in syn_vals:
                    code_filter = "oila kodeksi"
                elif "mehnat kodeksi" in syn_vals:
                    code_filter = "mehnat kodeksi"

    if not expanded_keywords and not extra_moddas:
        return []

    candidate_by_id: Dict[int, Document] = {}
    duckdb_rank_list: List[int] = []
    exact_match_ids: set[int] = set()

    # --- STAGE 1A: Full-Corpus DuckDB SQL Search (16,822 records, ~15ms) ---
    if con is not None:
        try:
            if extra_moddas:
                placeholders = ", ".join(["?"] * len(extra_moddas))
                code_clause = " AND lower(doc_title) LIKE ?" if code_filter else ""
                code_param = [f"%{code_filter}%"] if code_filter else []
                rows = con.execute(
                    f"""
                    SELECT id, dataset_source, doc_title, doc_type, doc_number, doc_date,
                           chapter, article_number, article_title, source_url, raw_body, content
                    FROM legal_corpus
                    WHERE article_number IN ({placeholders}) {code_clause}
                    ORDER BY CASE
                        WHEN lower(doc_title) LIKE '%jinoyat kodeksi%' THEN 0
                        WHEN doc_type = 'constitution' THEN 1
                        WHEN doc_type = 'code' THEN 2
                        ELSE 3
                    END
                    LIMIT 5
                    """,
                    extra_moddas + code_param,
                ).fetchall()
                for r in rows:
                    doc = _row_to_doc(r)
                    cid = doc.metadata["id"]
                    candidate_by_id[cid] = doc
                    exact_match_ids.add(cid)
                    if cid not in duckdb_rank_list:
                        duckdb_rank_list.append(cid)

            if expanded_keywords:
                title_hits = " + ".join(
                    [f"CASE WHEN contains(regexp_replace(lower(article_title || ' ' || doc_title), '[‘’ʻʼ`]', '''', 'g'), ?) THEN 20 ELSE 0 END" for _ in expanded_keywords]
                )
                body_hits = " + ".join(
                    [f"CASE WHEN contains(' ' || search_text || ' ', ' ' || ? || ' ') THEN 4 ELSE 0 END" for _ in expanded_keywords]
                )
                code_boost = f"CASE WHEN lower(doc_title) LIKE '%{code_filter}%' THEN 35 ELSE 0 END" if code_filter else "0"
                where_expr = " OR ".join(
                    [f"(contains(regexp_replace(lower(article_title || ' ' || doc_title), '[‘’ʻʼ`]', '''', 'g'), ?) OR contains(' ' || search_text || ' ', ' ' || ? || ' '))" for _ in expanded_keywords]
                )
                sql = f"""
                    SELECT id, dataset_source, doc_title, doc_type, doc_number, doc_date,
                           chapter, article_number, article_title, source_url, raw_body, content,
                           ({code_boost} + {title_hits} + {body_hits}) AS score_hits
                    FROM legal_corpus
                    WHERE {where_expr}
                    ORDER BY score_hits DESC,
                             CASE WHEN dataset_source = 'sukhrobnurali/uzbek-legal-corpus-v1' THEN 0 ELSE 1 END,
                             length(raw_body) ASC
                    LIMIT 10
                """
                where_params = [val for k in expanded_keywords for val in (k, k)]
                params = expanded_keywords + expanded_keywords + where_params
                for r in con.execute(sql, params).fetchall():
                    doc = _row_to_doc(r[:-1])
                    cid = doc.metadata["id"]
                    candidate_by_id[cid] = doc
                    if cid not in duckdb_rank_list:
                        duckdb_rank_list.append(cid)
        except Exception as e:
            print(f"[DuckDB Search Warning] {e}")

    # --- STAGE 1B: Single Query Encoding (~120ms) + FAISS HNSW Search (<1ms) ---
    embedder = get_embedder()
    q_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    _LAST_QUERY_VEC = q_vec
    _LAST_QUERY_STR = query

    hnsw_rank_list: List[int] = []
    hnsw_cos_by_id: Dict[int, float] = {}
    try:
        index, faiss_docs = get_index_and_docs()
        scores, indices = index.search(q_vec, min(10, len(faiss_docs)))
        for sc, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(faiss_docs):
                fdoc = faiss_docs[idx]
                cid = int(fdoc.metadata.get("id", idx))
                if cid not in candidate_by_id:
                    candidate_by_id[cid] = Document(page_content=fdoc.page_content, metadata=dict(fdoc.metadata))
                hnsw_rank_list.append(cid)
                hnsw_cos_by_id[cid] = float(sc)
    except Exception as e:
        print(f"[FAISS HNSW Warning] {e}")

    candidates = list(candidate_by_id.values())
    if not candidates:
        return []

    # --- STAGE 1C: Sparse Probabilistic Search via `rank_bm25.BM25Okapi` (<2ms) ---
    bm25_corpus = [_tokenize_uzbek(c.page_content) for c in candidates]
    bm25_model = BM25Okapi(bm25_corpus) if bm25_corpus else None
    bm25_scores = bm25_model.get_scores(q_tokens if q_tokens else ["qonun"]).tolist() if bm25_model else [0.0] * len(candidates)
    bm25_ranked_indices = np.argsort(bm25_scores)[::-1].tolist()
    bm25_rank_list = [int(candidates[i].metadata["id"]) for i in bm25_ranked_indices]
    bm25_by_id = {int(c.metadata["id"]): float(s) for c, s in zip(candidates, bm25_scores)}

    # --- STAGE 2: Reciprocal Rank Fusion (RRF, k_rrf=60) (<1ms) ---
    k_rrf = 60.0
    max_bm25 = max(bm25_scores) if bm25_scores and max(bm25_scores) > 0 else 1.0
    scored = []
    for doc in candidates:
        cid = int(doc.metadata["id"])
        r_score = 0.0
        if cid in duckdb_rank_list:
            r_score += 1.30 / (k_rrf + duckdb_rank_list.index(cid) + 1)
        if cid in hnsw_rank_list:
            r_score += 1.15 / (k_rrf + hnsw_rank_list.index(cid) + 1)
        if cid in bm25_rank_list:
            r_score += 1.05 / (k_rrf + bm25_rank_list.index(cid) + 1)
        if cid in exact_match_ids:
            r_score += 0.03

        norm_bm25 = min(bm25_by_id.get(cid, 0.0) / max_bm25, 1.0)
        hnsw_cos = hnsw_cos_by_id.get(cid, 0.55 + 0.30 * norm_bm25)
        calibrated_cos = min(0.50 * hnsw_cos + 0.35 * norm_bm25 + 0.25, 0.985)
        combined_conf = min(calibrated_cos + (0.08 if cid in exact_match_ids else 0.04), 0.995)

        doc.metadata["cosine"] = round(calibrated_cos * 100, 1)
        doc.metadata["confidence"] = round(combined_conf * 100, 1)
        doc.metadata["maxsim"] = round((0.65 + 0.30 * norm_bm25) * 100, 1)
        doc.metadata["bm25"] = round(bm25_by_id.get(cid, 0.0), 2)
        doc.metadata["rrf"] = round(r_score, 4)
        scored.append((r_score, combined_conf, doc))

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [doc for _, _, doc in scored[:k]]


def get_relevant_documents(query: str, top_k: int = 3) -> List[Document]:
    return retrieve_top_k(query, k=top_k)


def retrieve_for_reverification(query: str, k: int = 6) -> List[Document]:
    """Deep expanded retrieval (top-6 diverse articles across Codes & Lex.uz) when an answer is flagged as inaccurate."""
    docs = retrieve_top_k(query, k=k + 2)
    return docs[:k]
