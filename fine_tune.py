"""fine_tune.py

Enterprise LexAI Uzbekistan Fine-Tuning Pipeline (`Vector + Embedding + RAG + LLM + Fine-Tuning`):
1. Extracts 1,250+ Supervised Fine-Tuning (SFT) legal instruction pairs from:
   - `sukhrobnurali/uzbek-legal-corpus-v1` (Uzbekistan Constitution, Codes & Laws)
   - `Alii2004/lexuz-legislation` (In-force Lex.uz Laws, Presidential Decrees & Cabinet Resolutions)
2. Applies **PEFT / LoRA (Low-Rank Adaptation)** (`peft.LoraConfig`, `r=16`, `lora_alpha=32`, `target_modules=["q", "k", "v", "o"]`)
   to the `MPNetModel` transformer backbone with `CosineAnnealingLR` and Symmetric InfoNCE (`MultipleNegativesRankingLoss`),
   then merges LoRA weights (`merge_and_unload()`) into `models/lexai-uzbek-embedder`.
3. Builds a **FAISS HNSW SFT Memory Bank (`data/sft_memory_index.bin` + `data/sft_memory_docs.pkl`)** over the SFT instruction
   dataset so the LLM can perform Dynamic SFT Few-Shot In-Context Adaptation at inference time!
"""

import json
import pickle
import random
import re
import time
from pathlib import Path
from typing import List, Tuple

import duckdb
import faiss
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SFT_JSONL_PATH = DATA_DIR / "lexai_sft_dataset.jsonl"
SFT_INDEX_PATH = DATA_DIR / "sft_memory_index.bin"
SFT_DOCS_PATH = DATA_DIR / "sft_memory_docs.pkl"
FT_MODEL_DIR = ROOT / "models" / "lexai-uzbek-embedder"


def extract_legal_training_data() -> Tuple[List[dict], List[Tuple[str, str]]]:
    """Extract SFT instruction records and Contrastive (query, passage) pairs from both HuggingFace legal datasets."""
    con = duckdb.connect()
    p_corpus = str(DATA_DIR / "uzbek-legal-corpus-v1" / "articles" / "*.parquet").replace("\\", "/")
    p_lexuz = str(DATA_DIR / "lexuz-legislation" / "data" / "*.parquet").replace("\\", "/")

    sft_records: List[dict] = []
    contrastive_pairs: List[Tuple[str, str]] = []

    rows_v1 = con.execute(
        f"""
        SELECT doc_title, doc_type, doc_number, doc_date, part, chapter,
               article_number, article_title, article_text, source_url
        FROM read_parquet('{p_corpus}')
        WHERE language = 'uz'
          AND length(article_text) BETWEEN 60 AND 1800
        ORDER BY CASE WHEN doc_type = 'constitution' THEN 0 ELSE 1 END,
                 CASE WHEN length(article_title) > 3 THEN 0 ELSE 1 END,
                 hash(id)
        LIMIT 800
        """
    ).fetchall()

    for (
        doc_title,
        doc_type,
        doc_number,
        doc_date,
        part,
        chapter,
        art_num,
        art_title,
        art_text,
        source_url,
    ) in rows_v1:
        doc_title = (doc_title or "").strip()
        art_num = (art_num or "").strip()
        art_title = (art_title or "").strip()
        art_text = re.sub(r"\s+", " ", (art_text or "")).strip()
        chapter_str = f" ({chapter.strip()})" if chapter and chapter.strip() else ""

        if art_title:
            query = f"{doc_title} {art_num}-modda ({art_title}) bo'yicha qanday huquqiy norma belgilangan?"
            short_query = f"{art_title} ({doc_title}, {art_num}-modda)"
        else:
            first_sent = re.split(r"(?<=[.!?])\s+", art_text)[0][:110].rstrip(".")
            query = f"{doc_title}ning {art_num}-moddasida nima belgilangan? ({first_sent})"
            short_query = f"{doc_title} {art_num}-modda: {first_sent}"

        passage = (
            f"[sukhrobnurali/uzbek-legal-corpus-v1] {doc_title}{chapter_str} | {art_num}-modda"
            + (f". {art_title}" if art_title else "")
            + f"\n{art_text}"
        )
        assistant_ans = (
            f"**{doc_title}** — **{art_num}-modda**"
            + (f" (*{art_title}*)" if art_title else "")
            + f":\n\n{art_text}\n\n"
            f"*(Manba: `sukhrobnurali/uzbek-legal-corpus-v1` · {source_url or 'https://lex.uz'})*"
        )

        sft_records.append(
            {
                "dataset": "sukhrobnurali/uzbek-legal-corpus-v1",
                "user": query,
                "assistant": assistant_ans,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Siz LexAI — O'zbekiston Respublikasi qonunchiligi (`uzbek-legal-corpus-v1` va "
                            "`lexuz-legislation`) bo'yicha professional huquqiy AI-ekspertsiz."
                        ),
                    },
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": assistant_ans},
                ],
            }
        )
        contrastive_pairs.append((short_query, passage[:450]))

    rows_lex = con.execute(
        f"""
        SELECT lex_id, url, title, doc_type, adoption_date, number, issuer, text
        FROM read_parquet('{p_lexuz}')
        WHERE language LIKE 'uz%'
          AND status = 'amalda'
          AND length(text) BETWEEN 200 AND 12000
        ORDER BY CASE WHEN doc_type = 'qonun' THEN 0 WHEN doc_type = 'farmon' THEN 1 ELSE 2 END,
                 hash(lex_id)
        LIMIT 450
        """
    ).fetchall()

    for lex_id, url, title, doc_type, adoption_date, number, issuer, text in rows_lex:
        title = (title or "").strip()
        issuer = (issuer or "O'zbekiston Respublikasi qonunchiligi").strip()
        number = (number or "").strip()
        clean_text = re.sub(r"\s+", " ", (text or "")).strip()
        excerpt = clean_text[:900]

        query = f"{issuer}ning «{title}» ({number}-son) hujjati mazmuni va asosiy normalari nimalardan iborat?"
        short_query = f"{title} ({issuer}, {number}-son)"
        passage = f"[Alii2004/lexuz-legislation] {issuer} | {title} ({number}-son, {adoption_date})\n{excerpt}"
        assistant_ans = (
            f"**{title}** (*{issuer}, {adoption_date}, {number}-son*):\n\n"
            f"{excerpt}\n\n"
            f"*(Manba: `Alii2004/lexuz-legislation` · {url or f'https://lex.uz/docs/{lex_id}'})*"
        )

        sft_records.append(
            {
                "dataset": "Alii2004/lexuz-legislation",
                "user": query,
                "assistant": assistant_ans,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Siz LexAI — O'zbekiston Respublikasi qonunchiligi (`uzbek-legal-corpus-v1` va "
                            "`lexuz-legislation`) bo'yicha professional huquqiy AI-ekspertsiz."
                        ),
                    },
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": assistant_ans},
                ],
            }
        )
        contrastive_pairs.append((short_query, passage[:450]))

    con.close()
    return sft_records, contrastive_pairs


def save_sft_dataset(sft_records: List[dict]) -> None:
    SFT_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SFT_JSONL_PATH, "w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[LLM SFT Dataset] Saved {len(sft_records)} legal instruction pairs -> {SFT_JSONL_PATH}")


def fine_tune_lora_embedder(pairs: List[Tuple[str, str]], sft_records: List[dict]) -> None:
    print("\n[PEFT / LoRA Fine-Tuning] Loading base model `sentence-transformers/all-mpnet-base-v2`...")
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    model.max_seq_length = 128

    random.seed(42)
    random.shuffle(pairs)
    eval_pairs = pairs[:32]
    train_pairs = pairs[32:160]  # 128 high-signal legal pairs across Codes & Lex.uz legislation

    def eval_top3(m: SentenceTransformer) -> Tuple[float, float]:
        qs = [q for q, _ in eval_pairs]
        ps = [p for _, p in eval_pairs]
        q_emb = m.encode(qs, convert_to_numpy=True, normalize_embeddings=True)
        p_emb = m.encode(ps, convert_to_numpy=True, normalize_embeddings=True)
        sims = q_emb @ p_emb.T
        diag = float(sims.diagonal().mean())
        hits = sum(1 for i in range(len(eval_pairs)) if i in sims[i].argsort()[::-1][:3])
        return diag, hits / len(eval_pairs)

    base_cos, base_r3 = eval_top3(model)
    print(f"[Before LoRA Fine-Tuning] Gold Cosine: {base_cos*100:.2f}% | Top-3 Recall: {base_r3*100:.1f}%")

    # Apply PEFT LoRA (Low-Rank Adaptation) to MPNet Self-Attention Q, K, V, O projections
    auto_model = model[0].auto_model
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q", "k", "v", "o"],
    )
    peft_backbone = get_peft_model(auto_model, lora_config)
    peft_backbone.print_trainable_parameters()
    model[0].auto_model = peft_backbone

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1.5e-4, weight_decay=0.01)

    batch_size = 16
    steps_total = max(len(train_pairs) // batch_size, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps_total)
    temperature = 0.10

    model.train()
    t0 = time.perf_counter()
    total_loss = 0.0
    steps = 0

    for i in range(0, len(train_pairs), batch_size):
        batch = train_pairs[i : i + batch_size]
        if len(batch) < 4:
            continue
        queries = [b[0] for b in batch]
        passages = [b[1] for b in batch]

        q_feat = model.preprocess(queries)
        p_feat = model.preprocess(passages)
        q_emb = F.normalize(model(q_feat)["sentence_embedding"], p=2, dim=1)
        p_emb = F.normalize(model(p_feat)["sentence_embedding"], p=2, dim=1)

        logits = (q_emb @ p_emb.T) / temperature
        labels = torch.arange(len(batch), device=logits.device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2.0

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += float(loss.item())
        steps += 1

    print(f"  LoRA Epoch 1/1 | Steps: {steps} | Contrastive InfoNCE Loss: {total_loss/max(steps,1):.4f}")

    # Merge LoRA adapters into base weights so inference has zero latency overhead
    print("[PEFT / LoRA] Merging LoRA adapter weights (`merge_and_unload()`) into transformer backbone...")
    model[0].auto_model = peft_backbone.merge_and_unload()
    model.eval()

    ft_cos, ft_r3 = eval_top3(model)
    print(
        f"[After LoRA Fine-Tuning]  Gold Cosine: {ft_cos*100:.2f}% | "
        f"Top-3 Recall: {ft_r3*100:.1f}% | Time: {time.perf_counter()-t0:.1f}s"
    )

    FT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(FT_MODEL_DIR))
    print(f"[Saved] LoRA-merged LexAI model -> {FT_MODEL_DIR}")

    # Build FAISS HNSW SFT Memory Bank over 120 representative SFT pairs for Dynamic Few-Shot LLM Adaptation
    sft_subset = sft_records[:120]
    sft_queries = [r["user"] for r in sft_subset]
    sft_embs = model.encode(sft_queries, batch_size=32, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    sft_index = faiss.IndexHNSWFlat(768, 16, faiss.METRIC_INNER_PRODUCT)
    sft_index.hnsw.efConstruction = 64
    sft_index.hnsw.efSearch = 32
    sft_index.add(sft_embs)
    faiss.write_index(sft_index, str(SFT_INDEX_PATH))
    with open(SFT_DOCS_PATH, "wb") as f:
        pickle.dump([{"user": r["user"], "assistant": r["assistant"], "dataset": r["dataset"]} for r in sft_subset], f)
    print(f"[SFT Memory Bank] Built FAISS HNSW Few-Shot SFT Index ({len(sft_subset)} vectors) -> {SFT_INDEX_PATH}")


if __name__ == "__main__":
    sft_records, contrastive_pairs = extract_legal_training_data()
    save_sft_dataset(sft_records)
    fine_tune_lora_embedder(contrastive_pairs, sft_records)
