import numpy as np
import pytest

from src.config import load_config
from src.retrieval import bm25, rerank, vector

WORDS = ("gold", "loan", "kyc", "dividend")


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        rows = np.array([[t.lower().count(w) + 0.01 for w in WORDS] for t in texts])
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class FakeReranker:
    def predict(self, pairs):
        return [0.9 if set(q.lower().split()) & set(d.lower().split()) else 0.01 for q, d in pairs]


def make_chunk(i, text, date="2025-11-28"):
    return {"chunk_id": f"D{i}::p1::c1", "doc_id": f"D{i}", "title": "T", "circular_no": f"RBI/2025-26/{i}",
            "date": date, "page": 1, "section": "", "url": "u", "text": text, "token_count": 5,
            "status": "in_force"}


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(vector, "_model", lambda name: FakeEmbedder())
    monkeypatch.setattr(rerank, "_model", lambda name: FakeReranker())
    cfg = load_config()
    cfg["vector_store"]["url"] = ":memory:"
    cfg["paths"]["bm25_file"] = str(tmp_path / "bm25.pkl")
    chunks = [make_chunk(1, "gold loan ratio", "2020-01-01"), make_chunk(2, "kyc rules"),
              make_chunk(3, "dividend norms"), make_chunk(4, "gold loan limit")]
    vector.build_index(chunks, cfg)
    bm25.configure(cfg)
    bm25.build_index(chunks)
    return cfg
