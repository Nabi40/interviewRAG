from __future__ import annotations
import os
from pathlib import Path

import chromadb

from ingestion.chunker import chunk_text
from rag_engine.utils.embeddings import embed_text

ROOT = Path(__file__).resolve().parents[1]          # interviewRAG/
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "vector_store" / "chroma_db"        # new folder
COLLECTION_NAME = "system_design_docs"

def read_all_txt_files(data_dir: Path) -> list[tuple[str, str]]:
    """
    Returns list of (doc_id, text_chunk)
    """
    chunks: list[tuple[str, str]] = []

    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(".txt"):
                fp = Path(root) / file
                content = fp.read_text(encoding="utf-8", errors="ignore")
                file_chunks = chunk_text(content)

                for i, ch in enumerate(file_chunks):
                    doc_id = f"{fp.relative_to(data_dir)}::chunk{i}"
                    chunks.append((doc_id, ch))

    return chunks

def main():
    pairs = read_all_txt_files(DATA_DIR)
    if not pairs:
        raise SystemExit("No .txt files found in /data. Add some docs first.")

    ids = [p[0] for p in pairs]
    docs = [p[1] for p in pairs]

    # embed
    vectors = embed_text(docs)  # numpy (N, dim) float32

    # persist chroma locally
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # optional: avoid duplicates on rerun
    # NOTE: Chroma throws if IDs exist; simplest is delete + recreate.
    # If you want incremental ingestion, we can check existing IDs.
    try:
        collection.delete(ids=ids)
    except Exception:
        pass

    collection.add(
        ids=ids,
        documents=docs,
        embeddings=vectors.tolist()   # Chroma expects list
    )

    print(f"✅ Ingested {len(docs)} chunks into ChromaDB")
    print(f"✅ DB path: {DB_DIR}")
    print(f"✅ Collection: {COLLECTION_NAME}")

if __name__ == "__main__":
    main()
