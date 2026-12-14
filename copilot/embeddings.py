"""
copilot/embeddings.py — Semantic Vector Search with Cosine Similarity (v0.5)

Concepts you will learn here:
1. Text Embeddings: converting text ("Organic Milk 1 Gal") into a 768-dimensional
   meaning vector using Gemini (`gemini-embedding-001` with Matryoshka dimension 768)
2. Caching: storing vectors in SQLite (`item_embeddings`) so we only embed each
   transaction once (saves API cost & latency!)
3. Cosine Similarity in NumPy: the exact linear-algebra formula powering vector
   databases like pgvector, Pinecone, and Qdrant:
       cos_sim(A, q) = (A · q) / (||A|| * ||q||)
"""

import json
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

import db

load_dotenv()

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise ValueError("Missing GEMINI_API_KEY in .env.")
    return genai.Client(api_key=api_key)


def _embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Call Gemini Embeddings API in batches of 50 texts."""
    client = _get_client()
    vectors: list[list[float]] = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBED_DIM,
            ),
        )
        vectors.extend([list(e.values) for e in resp.embeddings])
    return vectors


def sync_transaction_embeddings(df: pd.DataFrame) -> dict[int, np.ndarray]:
    """
    Ensure every transaction in `df` has a cached embedding vector in SQLite.
    Only calls the API for brand-new or modified rows!
    """
    if df.empty:
        return {}

    cached = db.get_cached_embeddings(EMBED_MODEL)
    to_embed_ids: list[int] = []
    to_embed_texts: list[str] = []
    vectors_by_id: dict[int, np.ndarray] = {}

    for _, row in df.iterrows():
        tx_id = int(row["id"])
        norm_text = f"{row['merchant']} | {row['item']} | {row['category']}".strip()
        if tx_id in cached and cached[tx_id][0] == norm_text:
            vectors_by_id[tx_id] = np.array(json.loads(cached[tx_id][1]), dtype=np.float32)
        else:
            to_embed_ids.append(tx_id)
            to_embed_texts.append(norm_text)

    if to_embed_texts:
        new_vecs = _embed_texts(to_embed_texts, task_type="RETRIEVAL_DOCUMENT")
        rows_to_save = []
        for tx_id, norm_text, vec in zip(to_embed_ids, to_embed_texts, new_vecs):
            vectors_by_id[tx_id] = np.array(vec, dtype=np.float32)
            rows_to_save.append((tx_id, norm_text, json.dumps(vec), EMBED_MODEL))
        db.upsert_embeddings(rows_to_save)

    return vectors_by_id


def semantic_search(query: str, top_k: int = 8) -> pd.DataFrame:
    """
    Search all saved transactions by *meaning* (not just exact keywords!).
    Example: searching "caffeine" finds "Iced Oat Latte" and "Cold Brew".
    """
    df = db.get_all_transactions()
    if df.empty or not query.strip():
        return pd.DataFrame()

    vectors_by_id = sync_transaction_embeddings(df)
    q_vec = np.array(
        _embed_texts([query.strip()], task_type="RETRIEVAL_QUERY")[0],
        dtype=np.float32,
    )

    # Stack all transaction vectors into one matrix (N x 768) for fast NumPy math
    tx_ids = [int(i) for i in df["id"].tolist() if int(i) in vectors_by_id]
    matrix = np.vstack([vectors_by_id[i] for i in tx_ids])

    # Cosine similarity = dot(matrix, q_vec) / (||row|| * ||q_vec||)
    q_norm = float(np.linalg.norm(q_vec)) or 1.0
    row_norms = np.linalg.norm(matrix, axis=1)
    row_norms = np.where(row_norms == 0, 1.0, row_norms)
    scores = (matrix @ q_vec) / (row_norms * q_norm)

    score_map = {tx_id: round(float(sc), 4) for tx_id, sc in zip(tx_ids, scores)}
    out = df[df["id"].isin(score_map)].copy()
    out["similarity"] = out["id"].map(score_map)
    return (
        out.sort_values("similarity", ascending=False)
        .head(int(top_k))
        .reset_index(drop=True)
    )
