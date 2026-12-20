"""Rebuild the persisted ChromaDB cosine index from data/help_center.json.

Run from repository root:
    python scripts/partD_build_index.py
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.assistant import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL_NAME, load_help_center


def recursive_char_split(text: str, chunk_size: int = 300) -> list[str]:
    """Simple recursive character splitter matching chunk_size=300 check."""
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size
    return chunks


def build_index() -> dict[str, object]:
    os.chdir(REPO_ROOT)
    docs = load_help_center()

    max_text_len = max(len(d["text"]) for d in docs)
    max_indexed_len = max(len(d["indexed_text"]) for d in docs)
    chunks_text = sum(len(recursive_char_split(d["text"], 300)) for d in docs)
    chunks_indexed = sum(len(recursive_char_split(d["indexed_text"], 300)) for d in docs)
    assert chunks_text == len(docs) and chunks_indexed == len(docs), "Chunk count mismatch!"

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    indexed_texts = [d["indexed_text"] for d in docs]
    embeddings = embedder.encode(indexed_texts, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Assert dimension (384 for all-MiniLM-L6-v2) and unit length within 1e-6
    assert embeddings.shape == (len(docs), 384), f"Unexpected embedding shape: {embeddings.shape}"
    norms = np.linalg.norm(embeddings, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    assert max_norm_err < 1e-6, f"Embeddings are not unit-length: max_err={max_norm_err}"

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[d["doc_id"] for d in docs],
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"category": d["category"], "doc_id": d["doc_id"]} for d in docs],
    )

    col_count = int(collection.count())
    assert col_count == len(docs)

    # Demonstrate metadata-filtered query (refund policies only: category == "RF")
    demo_query = "How many days does a cancelled order refund take?"
    q_emb = embedder.encode([demo_query], normalize_embeddings=True)[0].tolist()
    filtered = collection.query(
        query_embeddings=[q_emb],
        n_results=3,
        where={"category": "RF"},
        include=["documents", "distances", "metadatas"],
    )
    filtered_hits = [
        {
            "doc_id": doc_id,
            "category": meta["category"],
            "cosine_sim": float(1.0 - dist),
            "document": doc_txt,
        }
        for doc_id, meta, dist, doc_txt in zip(
            filtered["ids"][0],
            filtered["metadatas"][0],
            filtered["distances"][0],
            filtered["documents"][0],
        )
    ]

    print(f"Indexed {col_count} documents into {CHROMA_DIR} (collection='{COLLECTION_NAME}', space='cosine').")
    print(f"Embedding dim=384, max unit-norm error={max_norm_err:.3e}")
    print(f"Max policy text length={max_text_len} chars | Max indexed '<doc_id>: <text>' length={max_indexed_len} chars")
    print(f"Recursive splitter (chunk_size=300): {chunks_text} chunks (text alone), {chunks_indexed} chunks (indexed)")
    print(f"Metadata-filtered query (where category='RF'): {demo_query!r}")
    for h in filtered_hits:
        print(f"  {h['doc_id']} (cat={h['category']}, sim={h['cosine_sim']:.4f}): {h['document']}")

    return {
        "count": col_count,
        "dim": 384,
        "max_norm_err": max_norm_err,
        "max_text_len": max_text_len,
        "max_indexed_len": max_indexed_len,
        "demo_query": demo_query,
        "filtered_hits": filtered_hits,
    }


if __name__ == "__main__":
    build_index()
