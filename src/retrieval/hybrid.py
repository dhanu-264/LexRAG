"""Rank fusion and the configurable retrieval entry point."""
from src.retrieval import bm25, rerank, vector
from src.retrieval.common import results


def rrf_fuse(rankings: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion over several rankings."""
    scores: dict[str, float] = {}
    chunks: dict[str, dict] = {}
    for ranking in rankings:
        for hit in ranking:
            key = hit["chunk"]["chunk_id"]
            chunks[key] = hit["chunk"]
            scores[key] = scores.get(key, 0.0) + 1 / (k + hit["rank"])
    order = sorted(scores, key=lambda key: (-scores[key], key))
    return results([(chunks[key], scores[key]) for key in order], "rrf")


def retrieve(query: str, cfg: dict, filters: dict | None = None) -> list[dict]:
    """Run vector, hybrid or hybrid_rerank and return the final top results."""
    r = cfg["retrieval"]
    for module in (vector, bm25, rerank):
        module.configure(cfg)
    dense = vector.search(query, r["vector_top_k"], filters)
    if r["mode"] == "vector":
        return dense[: r["rerank_top_k"]]
    fused = rrf_fuse([dense, bm25.search(query, r["bm25_top_k"], filters)], r["rrf_k"])
    if r["mode"] == "hybrid":
        return fused[: r["rerank_top_k"]]
    return rerank.rerank(query, fused[:30], r["rerank_top_k"])
