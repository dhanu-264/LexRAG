"""Embedding search in Qdrant."""
import os
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models

from src.ingest.prototype_gate import embed_text
from src.retrieval.common import results

_cfg: dict = {}
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def configure(cfg: dict) -> None:
    """Set the config used by build_index and search."""
    _cfg.clear()
    _cfg.update(cfg)


@lru_cache
def _model(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@lru_cache
def _client(url: str) -> QdrantClient:
    if url == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None)


def _encode(texts: list[str]):
    e = _cfg["embedding"]
    return _model(e["model"]).encode(texts, batch_size=e["batch_size"],
                                     normalize_embeddings=e["normalize"])


def build_index(chunks: list[dict], cfg: dict) -> None:
    """Recreate the collection and upsert all chunks."""
    configure(cfg)
    client = _client(cfg["vector_store"]["url"])
    name = cfg["vector_store"]["collection"]
    vectors = _encode([embed_text(c) for c in chunks])
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    client.upload_points(name, [models.PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])), vector=v.tolist(), payload=c)
        for c, v in zip(chunks, vectors)], wait=True)


@lru_cache(maxsize=2048)
def _query_vector(model_name: str, query: str) -> tuple:
    """Embed a query once and remember it."""
    return tuple(_encode([QUERY_PREFIX + query])[0].tolist())


def search(query: str, k: int, filters: dict | None = None) -> list[dict]:
    """Return the top k chunks by cosine similarity."""
    f = filters or {}
    must = []
    if f.get("date_from") or f.get("date_to"):
        must.append(models.FieldCondition(key="date", range=models.DatetimeRange(
            gte=f.get("date_from"), lte=f.get("date_to"))))
    query_filter = models.Filter(must=must, must_not=[models.FieldCondition(
        key="status", match=models.MatchValue(value="withdrawn"))])
    hits = _client(_cfg["vector_store"]["url"]).query_points(
        _cfg["vector_store"]["collection"], query=list(_query_vector(_cfg["embedding"]["model"], query)),
        query_filter=query_filter, limit=k).points
    return results([(h.payload, h.score) for h in hits], "vector")
