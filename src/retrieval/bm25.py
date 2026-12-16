"""Keyword search with BM25."""
import pickle
import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.ingest.prototype_gate import embed_text
from src.retrieval.common import allowed, results

_path = Path("data/processed/bm25.pkl")


def configure(cfg: dict) -> None:
    """Set where the index is stored."""
    global _path
    _path = Path(cfg["paths"]["bm25_file"])


def tokenize(text: str) -> list[str]:
    """Lowercase, keeping numbers and slashed identifiers together."""
    return re.findall(r"[a-z0-9]+(?:[/.\-][a-z0-9]+)*", text.lower())


def build_index(chunks: list[dict]) -> None:
    """Tokenise and pickle the index."""
    corpus = [tokenize(f"{c['circular_no']} {embed_text(c)}") for c in chunks]
    _path.parent.mkdir(parents=True, exist_ok=True)
    _path.write_bytes(pickle.dumps((BM25Okapi(corpus), [set(t) for t in corpus], chunks)))
    _load.cache_clear()


@lru_cache
def _load(path: Path):
    return pickle.loads(path.read_bytes())  # only load an index you built yourself


def search(query: str, k: int, filters: dict | None = None) -> list[dict]:
    """Return the top k chunks sharing at least one term with the query."""
    index, terms, chunks = _load(_path)
    words = tokenize(query)
    scores = index.get_scores(words)
    hits = [i for i in range(len(chunks)) if terms[i] & set(words) and allowed(chunks[i], filters)]
    hits.sort(key=lambda i: scores[i], reverse=True)
    return results([(chunks[i], scores[i]) for i in hits[:k]], "bm25")
