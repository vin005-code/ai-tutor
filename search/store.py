"""Persistent chunk store with FAISS search and metadata filtering.

One JSON file holds chunk text, embeddings and metadata; the FAISS index is
rebuilt in memory whenever that file changes. Writes are atomic.
"""
import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np


def _time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.astimezone()


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.files = self.root / "files"
        self.path = self.root / "index.json"
        self._lock = threading.Lock()
        self._stamp = None
        self._state = ({"version": "empty", "docs": {}}, [], None)

    def _load(self):
        """Return (data, rows, faiss_index) as one consistent snapshot."""
        with self._lock:
            stamp = None
            if self.path.exists():
                info = self.path.stat()
                stamp = (info.st_mtime_ns, info.st_size, info.st_ino)
            if stamp != self._stamp:
                data = json.loads(self.path.read_text("utf-8")) if stamp else {"version": "empty", "docs": {}}
                rows = [(doc_id, chunk) for doc_id, doc in data["docs"].items() for chunk in doc["chunks"]]
                index = None
                if rows:
                    vectors = np.array([c["embedding"] for _, c in rows], dtype="float32")
                    index = faiss.IndexFlatIP(vectors.shape[1])  # cosine: vectors are normalised
                    index.add(vectors)
                self._state, self._stamp = (data, rows, index), stamp
            return self._state

    def version(self):
        return self._load()[0]["version"]

    def docs(self):
        """A shallow copy, safe to modify and pass back to `save`."""
        return dict(self._load()[0]["docs"])

    def save(self, docs):
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"version": uuid.uuid4().hex, "docs": docs}), "utf-8")
        os.replace(temporary, self.path)

    @staticmethod
    def _matches(doc_id, doc, filters):
        if filters.get("doc_ids") and doc_id not in filters["doc_ids"]:
            return False
        if filters.get("file_names") and doc["file_name"] not in filters["file_names"]:
            return False
        if filters.get("mime_types") and doc["mime_type"] not in filters["mime_types"]:
            return False
        if filters.get("modified_after") and _time(doc["modified_time"]) <= _time(filters["modified_after"]):
            return False
        return True

    def search(self, vector, limit=5, filters=None, min_score=0.0):
        data, rows, index = self._load()
        if index is None:
            return []
        # Rank everything when filtering so filtered-out rows cannot crowd out matches.
        k = len(rows) if filters else min(limit, len(rows))
        scores, ids = index.search(np.array([vector], dtype="float32"), k)
        hits = []
        for score, i in zip(scores[0], ids[0]):
            if i < 0 or score < min_score:
                break
            doc_id, chunk = rows[i]
            doc = data["docs"][doc_id]
            if filters and not self._matches(doc_id, doc, filters):
                continue
            hits.append({"doc_id": doc_id, "file_name": doc["file_name"], "source": "gdrive",
                         "page": chunk["page"], "section": chunk["section"],
                         "chunk_text": chunk["chunk_text"], "score": float(score)})
            if len(hits) == limit:
                break
        return hits
