from __future__ import annotations
from pathlib import Path

import chromadb
from rag_engine.utils.embeddings import embed_text

ROOT = Path(__file__).resolve().parents[2]
DB_DIR = ROOT / "vector_store" / "chroma_db"
COLLECTION_NAME = "system_design_docs"

_client = None
_collection = None

def _load():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(DB_DIR))
        _collection = _client.get_or_create_collection(name=COLLECTION_NAME)

def retrieve_context(query: str, k: int = 5) -> list[dict]:
    _load()

    q_emb = embed_text([query])[0].tolist()

    results = _collection.query(
        query_embeddings=[q_emb],
        n_results=k,
        include=["documents", "distances"]
    )

    docs = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]
    ids  = results.get("ids", [[]])[0]   # ✅ returned by default

    out = []
    for i in range(len(docs)):
        out.append({
            "id": ids[i],
            "distance": float(dists[i]) if i < len(dists) else None,
            "text": docs[i],
        })
    return out
