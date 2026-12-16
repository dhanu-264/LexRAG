"""Cross-encoder reranking."""
from functools import lru_cache

from src.ingest.prototype_gate import embed_text
from src.retrieval.common import results

_name = "BAAI/bge-reranker-base"


def configure(cfg: dict) -> None:
    """Set the reranker model."""
    global _name
    _name = cfg["retrieval"]["rerank_model"]


@lru_cache
def _model(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name, max_length=512)


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Return the top_k candidates by cross-encoder score (0 to 1)."""
    if not candidates:
        return []
    scores = _model(_name).predict([(query, embed_text(c["chunk"])) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda p: p[1], reverse=True)[:top_k]
    return results([(c["chunk"], s) for c, s in ranked], "rerank")
