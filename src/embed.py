"""embed.py

Enterprise Vector & Neural Embedding Engine for LexAI Uzbekistan:
1. Dense Bi-Encoder (`models/lexai-uzbek-embedder`, LoRA/PEFT Fine-Tuned MPNet, 768-d L2-normalized)
2. FAISS HNSW Graph Vector Index (`faiss.IndexHNSWFlat`, M=32, efConstruction=128, efSearch=64, Inner Product)
3. ColBERT-style Late-Interaction Token MaxSim Reranker (`compute_colbert_maxsim`)
"""

import pickle
from pathlib import Path
from typing import List

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from loaders import Document

INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "faiss_index.bin"
BM25_PATH = Path(__file__).resolve().parent.parent / "data" / "bm25_index.pkl"
FT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "lexai-uzbek-embedder"

_EMBEDDER = None
_ACTIVE_MODEL_NAME = "all-mpnet-base-v2"


def get_embedder() -> SentenceTransformer:
    global _EMBEDDER, _ACTIVE_MODEL_NAME
    if _EMBEDDER is None:
        if (FT_MODEL_PATH / "config.json").is_file() or (FT_MODEL_PATH / "modules.json").is_file():
            _EMBEDDER = SentenceTransformer(str(FT_MODEL_PATH))
            _ACTIVE_MODEL_NAME = "lexai-uzbek-embedder (LoRA/PEFT Fine-Tuned ⚖️)"
        else:
            _EMBEDDER = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
            _ACTIVE_MODEL_NAME = "all-mpnet-base-v2"
        _EMBEDDER.max_seq_length = 128
    return _EMBEDDER


def get_active_model_name() -> str:
    get_embedder()
    return _ACTIVE_MODEL_NAME


def embed_documents(docs: List[Document], batch_size: int = 32) -> np.ndarray:
    """Convert Document objects into L2-normalized 768-d float32 dense vectors."""
    texts = [doc.page_content[:512] for doc in docs]
    embedder = get_embedder()
    embeddings = embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype("float32")


def build_faiss_index(docs: List[Document], dim: int = 768) -> faiss.Index:
    """Build an enterprise FAISS HNSW (`IndexHNSWFlat`) graph vector index on L2-normalized vectors."""
    embeddings = embed_documents(docs)
    # HNSW graph with M=32 links per node and Inner Product (Cosine Similarity on unit vectors)
    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 128
    index.hnsw.efSearch = 64
    index.add(embeddings)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with open(INDEX_PATH.with_suffix(".pkl"), "wb") as f:
        pickle.dump(docs, f)
    return index


def load_faiss_index() -> faiss.Index:
    """Load the persisted FAISS HNSW vector index from disk."""
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(f"FAISS HNSW index not found at {INDEX_PATH}. Run build_index.py first.")
    index = faiss.read_index(str(INDEX_PATH))
    if hasattr(index, "hnsw"):
        index.hnsw.efSearch = 64
    return index


def load_documents_for_index() -> List[Document]:
    """Load the document metadata dump saved alongside the FAISS HNSW index."""
    pkl_path = INDEX_PATH.with_suffix(".pkl")
    if not pkl_path.is_file():
        raise FileNotFoundError(f"Document dump not found at {pkl_path}")
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def compute_bi_and_colbert_scores(query: str, passages: List[str]) -> tuple[np.ndarray, List[float], List[float]]:
    """Single-Pass Joint Bi-Encoder Cosine + ColBERT Late-Interaction Token MaxSim Reranker:
    Runs a SINGLE batched transformer forward pass (`output_value=None`) over `[query] + passages`
    to extract both `sentence_embedding` (Bi-Encoder) and `token_embeddings` (ColBERT MaxSim) simultaneously!
    """
    embedder = get_embedder()
    if not passages:
        q_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
        return q_vec, [], []

    all_texts = [query] + [p[:320] for p in passages]
    with torch.no_grad():
        features = embedder.preprocess(all_texts)
        out = embedder(features)
        sent_embs = F.normalize(out["sentence_embedding"].float(), p=2, dim=-1)
        tok_embs = F.normalize(out["token_embeddings"].float(), p=2, dim=-1)
        attn_mask = features["attention_mask"].bool()

        q_sent = sent_embs[0]
        p_sents = sent_embs[1:]
        bi_cos_list = (p_sents @ q_sent).cpu().tolist()

        q_tok = tok_embs[0][attn_mask[0]]  # Active query tokens [Q_len, D]
        maxsim_list: List[float] = []
        for idx in range(1, len(all_texts)):
            p_tok = tok_embs[idx][attn_mask[idx]]  # Active passage tokens [P_len, D]
            sim_matrix = q_tok @ p_tok.T
            max_per_q = sim_matrix.max(dim=-1).values
            maxsim_list.append(float(max_per_q.mean().item()))

        q_vec_np = q_sent.unsqueeze(0).cpu().numpy().astype("float32")
    return q_vec_np, bi_cos_list, maxsim_list
