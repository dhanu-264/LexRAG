"""Shared filtering and result building."""


def allowed(chunk: dict, filters: dict | None) -> bool:
    """Apply date filters and always exclude withdrawn documents."""
    f = filters or {}
    return (chunk.get("status") != "withdrawn"
            and (not f.get("date_from") or chunk["date"] >= f["date_from"])
            and (not f.get("date_to") or chunk["date"] <= f["date_to"]))


def results(scored: list[tuple[dict, float]], source: str) -> list[dict]:
    """Build ranked retrieval results from (chunk, score) pairs."""
    return [{"chunk": c, "score": float(s), "source": source, "rank": i}
            for i, (c, s) in enumerate(scored, 1)]
