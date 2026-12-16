import pytest

from src.config import load_config
from src.ingest.chunker import chunk_document, count_tokens

DOC = {"doc_id": "D1", "title": "T", "circular_no": "RBI/2025-26/1", "date": "2025-11-28", "url": "u"}
TABLE = "| Item | Limit |\n|---|---|\n" + "\n".join(f"| row {i} | {i * 100} |" for i in range(20))
PAGES = [{"page": 1, "text": "Chapter I\n" + "\n".join(
             f"{i}. The bank shall keep records of each customer. " * 4 for i in range(1, 30))},
         {"page": 2, "text": "Annex\n" + TABLE + "\n" + "word " * 900}]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_limits_and_ids(cfg):
    chunks = chunk_document(DOC, PAGES, cfg)
    assert all(c["token_count"] == count_tokens(c["text"]) <= cfg["chunking"]["max_tokens"] for c in chunks)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert chunks == chunk_document(DOC, PAGES, cfg)
    assert {c["page"] for c in chunks} == {1, 2}


def test_small_table_stays_whole(cfg):
    assert sum(TABLE in c["text"] for c in chunk_document(DOC, PAGES, cfg)) == 1


def test_large_table_splits_between_rows(cfg):
    rows = [f"| row {i} | value {i} of the schedule |" for i in range(200)]
    page = {"page": 1, "text": "| A | B |\n|---|---|\n" + "\n".join(rows)}
    chunks = chunk_document(DOC, [page], cfg)
    assert len(chunks) > 1 and all(c["text"].startswith("| A | B |") for c in chunks)
    assert [l for c in chunks for l in c["text"].split("\n")[2:]] == rows
