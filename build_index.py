"""build_index.py

Enterprise LexAI Uzbekistan Index Builder (`Vector + Embedding + BM25 + DuckDB`):
1. `data/lexai_uzbekistan.duckdb`: Unified DuckDB columnar database over `sukhrobnurali/uzbek-legal-corpus-v1`
   (14,041 Constitution & Code articles) + `Alii2004/lexuz-legislation` (2,781 in-force Lex.uz laws & decrees).
2. `data/faiss_index.bin`: **FAISS HNSW (`IndexHNSWFlat`, M=32)** graph vector index built with
   the LoRA/PEFT Fine-Tuned `models/lexai-uzbek-embedder` Bi-Encoder.
3. `data/bm25_index.pkl`: **`rank_bm25.BM25Okapi`** sparse probabilistic lexical index for Reciprocal Rank Fusion (RRF).
"""

import pickle
import re
import sys
from pathlib import Path
from typing import List
import duckdb
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from loaders import Document
from embed import build_faiss_index, get_active_model_name, BM25_PATH

DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "lexai_uzbekistan.duckdb"


def _tokenize_uzbek(text: str) -> List[str]:
    norm = re.sub(r"[‘’ʻʼ`']", "'", text.lower())
    return [w for w in re.findall(r"[a-z0-9']+", norm) if len(w) >= 2]


def main():
    p_corpus = str(DATA_DIR / "uzbek-legal-corpus-v1" / "articles" / "*.parquet").replace("\\", "/")
    p_lexuz = str(DATA_DIR / "lexuz-legislation" / "data" / "*.parquet").replace("\\", "/")

    if DB_PATH.exists():
        DB_PATH.unlink()

    con = duckdb.connect(str(DB_PATH))
    print("[LexAI Indexer] Building unified `legal_corpus` table in DuckDB...")

    con.execute(
        f"""
        CREATE TABLE legal_corpus AS
        WITH combined AS (
            SELECT
                'sukhrobnurali/uzbek-legal-corpus-v1' AS dataset_source,
                coalesce(doc_title, '') AS doc_title,
                coalesce(doc_type, 'code') AS doc_type,
                coalesce(doc_number, '') AS doc_number,
                coalesce(doc_date, '') AS doc_date,
                trim(coalesce(part, '') || ' ' || coalesce(chapter, '')) AS chapter,
                coalesce(article_number, '') AS article_number,
                coalesce(article_title, '') AS article_title,
                coalesce(source_url, 'https://lex.uz') AS source_url,
                regexp_replace(coalesce(article_text, ''), '\\s+', ' ', 'g') AS raw_body
            FROM read_parquet('{p_corpus}')
            WHERE language = 'uz'
              AND length(article_text) >= 25

            UNION ALL

            SELECT
                'Alii2004/lexuz-legislation' AS dataset_source,
                coalesce(title, '') AS doc_title,
                coalesce(doc_type, 'qonun') AS doc_type,
                coalesce(number, '') AS doc_number,
                coalesce(adoption_date, '') AS doc_date,
                coalesce(issuer, 'O''zbekiston Respublikasi qonunchiligi') AS chapter,
                coalesce(number, CAST(lex_id AS VARCHAR)) AS article_number,
                coalesce(title, '') AS article_title,
                coalesce(url, 'https://lex.uz/docs/' || CAST(lex_id AS VARCHAR)) AS source_url,
                substr(regexp_replace(coalesce(text, ''), '\\s+', ' ', 'g'), 1, 2200) AS raw_body
            FROM read_parquet('{p_lexuz}')
            WHERE language LIKE 'uz%'
              AND status = 'amalda'
              AND length(text) >= 60
        )
        SELECT
            row_number() OVER () AS id,
            dataset_source,
            doc_title,
            doc_type,
            doc_number,
            doc_date,
            chapter,
            article_number,
            article_title,
            source_url,
            raw_body,
            '[' || dataset_source || '] ' || doc_title ||
            CASE WHEN article_number != '' THEN ' | ' || article_number || '-modda' ELSE '' END ||
            CASE WHEN article_title != '' AND article_title != doc_title THEN ' (' || article_title || ')' ELSE '' END ||
            chr(10) || raw_body AS content,
            regexp_replace(
                lower(doc_title || ' ' || chapter || ' ' || article_number || '-modda ' || article_title || ' ' || raw_body),
                '[‘’ʻʼ`]', '''', 'g'
            ) AS search_text
        FROM combined
        """
    )

    total_rows = con.execute("SELECT count(*) FROM legal_corpus").fetchone()[0]
    print(f"[LexAI Indexer] Total indexed legal norms in DuckDB: {total_rows:,}")

    faiss_rows = con.execute(
        """
        SELECT id, dataset_source, doc_title, doc_type, doc_number, doc_date,
               chapter, article_number, article_title, source_url, raw_body, content
        FROM legal_corpus
        ORDER BY CASE
            WHEN doc_type = 'constitution' THEN 0
            WHEN lower(doc_title) LIKE '%jinoyat kodeksi%' THEN 1
            WHEN lower(doc_title) LIKE '%maʼmuriy javobgarlik%' OR lower(doc_title) LIKE '%mamuriy%' THEN 2
            WHEN lower(doc_title) LIKE '%mehnat kodeksi%' THEN 3
            WHEN lower(doc_title) LIKE '%oila kodeksi%' THEN 4
            WHEN lower(doc_title) LIKE '%fuqarolik kodeksi%' THEN 5
            WHEN doc_type = 'code' THEN 6
            ELSE 7
        END,
        id
        LIMIT 2000
        """
    ).fetchall()
    con.close()

    faiss_docs: List[Document] = []
    bm25_tokenized_corpus: List[List[str]] = []

    for (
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
    ) in faiss_rows:
        chunk_label = f"{art_num}-modda" if art_num and str(art_num).isdigit() else (doc_num or f"ID #{cid}")
        doc = Document(
            page_content=content[:900],
            metadata={
                "id": cid,
                "source": ds_source,
                "doc_title": doc_title,
                "doc_type": doc_type,
                "doc_number": doc_num,
                "doc_date": doc_date,
                "bob": chapter or doc_title[:55],
                "modda": chunk_label,
                "article_title": art_title,
                "source_url": source_url,
                "chunk": f"{doc_title[:38]} · {chunk_label}",
                "raw_body": raw_body,
            },
        )
        faiss_docs.append(doc)
        bm25_tokenized_corpus.append(_tokenize_uzbek(content))

    print(f"[LexAI Indexer] Building BM25Okapi sparse index ({len(faiss_docs)} docs) -> {BM25_PATH}...")
    bm25 = BM25Okapi(bm25_tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)

    print(f"[LexAI Indexer] Building FAISS HNSW (`IndexHNSWFlat`) dense vector index with `{get_active_model_name()}`...")
    build_faiss_index(faiss_docs)
    print("[LexAI Indexer] All enterprise indexes (DuckDB + FAISS HNSW + BM25Okapi) are ready!")


if __name__ == "__main__":
    main()
