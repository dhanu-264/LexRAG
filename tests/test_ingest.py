import numpy as np
import pymupdf

from src.ingest.parser import parse_pdf
from src.ingest.prototype_gate import score
from src.ingest.scraper import parse_listing

HTML = """<table><tr><td><b>Commercial Banks</b></td></tr><tr><td><b>Nov 28, 2025</b></td></tr>
<tr><td><a href="BS_ViewMasDirections.aspx?id=13141">KYC Directions</a></td>
<td><a href="https://rbidocs.rbi.org.in/x/169MD.PDF">pdf</a></td></tr></table>"""


def test_listing():
    item = parse_listing(HTML, "https://rbi.org.in/scripts/list.aspx")[0]
    assert (item["doc_id"], item["date"], item["department"]) == ("RBI-MD-13141", "2025-11-28", "Commercial Banks")


def test_parser_strips_headers(tmp_path):
    pdf = pymupdf.open()
    for i in range(4):
        page = pdf.new_page()
        page.insert_text((72, 40), "Reserve Bank of India")
        page.insert_text((72, 200), f"Clause {'abcd'[i]} applies to every bank in this direction today.")
        page.insert_text((290, 800), str(i + 1))
    path = tmp_path / "a.pdf"
    pdf.save(path)
    for parser in ("pymupdf", "pdfplumber"):
        pages = parse_pdf(str(path), parser)
        assert len(pages) == 4
        assert all(p["text"].startswith("Clause") and p["text"].endswith("today.") for p in pages)


def test_gate_score():
    chunks = [{"doc_id": "a", "page": 1}, {"doc_id": "b", "page": 2}]
    questions = [{"doc_id": "a", "page": 1}, {"doc_id": "a", "page": 9}]
    assert score(questions, chunks, np.eye(2), np.eye(2)) == [True, False]
