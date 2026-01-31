from __future__ import annotations
import numpy as np
from functools import lru_cache
from sentence_transformers import SentenceTransformer

@lru_cache(maxsize=1)
def _get_model():
    return SentenceTransformer("BAAI/bge-base-en-v1.5")

def embed_text(texts: list[str]) -> np.ndarray:
    model = _get_model()
    embs = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )
    return embs.astype("float32")
