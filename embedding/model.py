"""Local embeddings (bge-small-en-v1.5 via fastembed), batched, with a query cache."""
import threading
from functools import lru_cache

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64
_model = None
_lock = threading.Lock()


def embed(texts):
    global _model
    with _lock:
        if _model is None:
            from fastembed import TextEmbedding
            _model = TextEmbedding(MODEL_NAME)
    v = np.array(list(_model.embed(texts, batch_size=BATCH_SIZE)), dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@lru_cache(maxsize=512)
def embed_query(text):
    return tuple(embed([text])[0].tolist())
