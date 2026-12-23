"""Per-topic persistence: data/<topicId>/{chunks.json, vectors.npy}"""

import json
import os
import numpy as np
from . import config as C


def tdir(topic_id: str) -> str:
    if not topic_id or not topic_id.isalnum():  # blocks path traversal like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    d = tdir(topic_id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    np.save(os.path.join(d, "vectors.npy"), vectors)


_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def load(topic_id: str):
    d = tdir(topic_id)
    if topic_id in _cache:
        return _cache[topic_id]
    chunks_path = os.path.join(d, "chunks.json")
    vecs_path = os.path.join(d, "vectors.npy")
    if not os.path.exists(chunks_path) or not os.path.exists(vecs_path):
        return None
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    vecs = np.load(vecs_path)
    obj = (chunks, vecs)
    _cache[topic_id] = obj
    return obj
