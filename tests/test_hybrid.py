import pytest

from src.retrieval.hybrid import retrieve, rrf_fuse
from tests.conftest import make_chunk


def test_rrf_by_hand():
    a, b, c = (make_chunk(i, "x") for i in (1, 2, 3))
    first = [{"chunk": a, "rank": 1}, {"chunk": b, "rank": 2}]
    second = [{"chunk": b, "rank": 1}, {"chunk": c, "rank": 2}]
    fused = rrf_fuse([first, second], 60)
    assert [h["chunk"]["doc_id"] for h in fused] == ["D2", "D1", "D3"]
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)


@pytest.mark.parametrize("mode", ["vector", "hybrid", "hybrid_rerank"])
def test_modes_and_date_filter(cfg, mode):
    cfg["retrieval"]["mode"] = mode
    hits = retrieve("gold loan", cfg, {"date_from": "2025-01-01"})
    assert hits[0]["chunk"]["doc_id"] == "D4"
    assert all(h["chunk"]["date"] >= "2025-01-01" for h in hits)
