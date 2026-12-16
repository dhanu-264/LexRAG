"""Offline end-to-end run: scrape, store, chunk, spot-check."""
import json

import pymupdf
import requests

from src.config import load_config
from src.ingest import chunker, scraper
from src.ingest.spot_check import report

HTML = """<table><tr><td><b>Nov 28, 2025</b></td></tr><tr>
<td><a href="BS_ViewMasDirections.aspx?id=1">KYC Directions</a></td>
<td><a href="https://rbidocs.rbi.org.in/x/1.PDF">pdf</a></td></tr></table>"""


def test_end_to_end(tmp_path, monkeypatch):
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "RBI/DOR/2025-26/169")
    page.insert_text((72, 120), "1. A bank shall verify the identity of every customer it serves.")
    pdf_bytes = pdf.tobytes()

    def fake_get(url, **kwargs):
        response = requests.Response()
        response.status_code = 404 if url.endswith("robots.txt") else 200
        response._content = pdf_bytes if url.endswith(".PDF") else HTML.encode()
        return response

    monkeypatch.setattr(scraper.requests, "get", fake_get)
    monkeypatch.setattr(scraper.time, "sleep", lambda seconds: None)
    scraper._robots.clear()
    cfg = load_config()
    cfg["paths"] |= {"raw_dir": str(tmp_path / "raw"),
                     "metadata_file": str(tmp_path / "documents.jsonl"),
                     "chunks_file": str(tmp_path / "chunks.jsonl")}
    scraper.run(cfg)
    scraper.run(cfg)  # resumable: no duplicates
    documents = (tmp_path / "documents.jsonl").read_text().splitlines()
    assert len(documents) == 1
    assert json.loads(documents[0])["circular_no"] == "RBI/DOR/2025-26/169"
    chunker.run(cfg)
    chunks = [json.loads(l) for l in (tmp_path / "chunks.jsonl").read_text().splitlines()]
    assert chunks[0]["page"] == 1 and "verify the identity" in chunks[0]["text"]
    assert "RBI-MD-1, page 1" in report(chunks)
