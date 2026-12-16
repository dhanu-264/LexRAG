"""PDF parsing with table-to-markdown conversion."""
import argparse
import logging
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from src.logging_setup import setup_logging

log = logging.getLogger(__name__)
PARSERS = ("pymupdf", "pdfplumber", "unstructured")


def to_markdown(rows: list[list]) -> str:
    """Convert table rows to a markdown table."""
    clean = [[" ".join(str(c or "").split()).replace("|", "/") for c in r] for r in rows]
    if not clean:
        return ""
    head = ["| " + " | ".join(clean[0]) + " |", "|" + "---|" * len(clean[0])]
    return "\n".join(head + ["| " + " | ".join(r) + " |" for r in clean[1:]])


def _pymupdf(path: str) -> list[dict]:
    import pymupdf

    pages = []
    with pymupdf.open(path) as pdf:
        for number, page in enumerate(pdf, 1):
            found = page.find_tables().tables
            boxes = [pymupdf.Rect(t.bbox) for t in found]
            tables = [to_markdown(t.extract()) for t in found]
            parts = [(box.y0, md) for box, md in zip(boxes, tables)]
            for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
                centre = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
                if not any(box.contains(centre) for box in boxes):
                    parts.append((y0, text.strip()))
            text = "\n".join(t for _, t in sorted(parts, key=lambda p: p[0]) if t)
            pages.append({"page": number, "text": text, "tables": tables})
    return pages


def _pdfplumber(path: str) -> list[dict]:
    import pdfplumber

    pages = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            found = page.find_tables()

            def outside(obj: dict) -> bool:
                return not any(t.bbox[0] <= obj.get("x0", -1) <= t.bbox[2]
                               and t.bbox[1] <= obj.get("top", -1) <= t.bbox[3] for t in found)

            tables = [to_markdown(t.extract()) for t in found]
            text = page.filter(outside).extract_text() or ""
            pages.append({"page": number, "text": "\n".join([text, *tables]).strip(),
                          "tables": tables})
    return pages


def _unstructured(path: str) -> list[dict]:
    from unstructured.partition.pdf import partition_pdf

    pages: dict[int, dict] = {}
    for element in partition_pdf(path, strategy="fast"):
        number = element.metadata.page_number or 1
        page = pages.setdefault(number, {"page": number, "text": "", "tables": []})
        page["text"] += str(element) + "\n"
        if element.category == "Table":
            page["tables"].append(str(element))
    return [pages[n] for n in sorted(pages)]


def _key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_repeated(pages: list[dict]) -> list[dict]:
    """Remove page numbers and edge lines repeated on over 60% of pages."""
    split = [p["text"].splitlines() for p in pages]

    def edge(i: int, n: int) -> bool:
        return i < 3 or i >= n - 3

    counts = Counter()
    for lines in split:
        counts.update({_key(l) for i, l in enumerate(lines)
                       if edge(i, len(lines)) and not l.startswith("|")})
    limit = max(3, math.floor(len(pages) * 0.6) + 1)
    for page, lines in zip(pages, split):
        kept = [l for i, l in enumerate(lines) if not (
            edge(i, len(lines)) and not l.startswith("|")
            and (counts[_key(l)] >= limit or re.fullmatch(r"(page\s*)?\d+", l.strip(), re.I)))]
        page["text"] = "\n".join(kept).strip()
    return pages


def parse_pdf(path: str, parser: str = "pymupdf") -> list[dict]:
    """Return one dict per page with text and markdown tables."""
    if parser not in PARSERS:
        raise ValueError(f"Unknown parser: {parser}")
    reader = {"pymupdf": _pymupdf, "pdfplumber": _pdfplumber, "unstructured": _unstructured}
    pages = strip_repeated(reader[parser](path))
    for page in pages:
        if len(page["text"]) < 50:
            log.warning("needs_ocr: %s page %d", path, page["page"])
    return pages


def compare_parsers(paths: list[str]) -> pd.DataFrame:
    """Run all parsers and report characters, empty pages and tables."""
    rows = []
    for parser in PARSERS:
        for path in paths:
            row = {"parser": parser, "file": Path(path).name}
            try:
                pages = parse_pdf(path, parser)
                row |= {"chars_per_page": sum(len(p["text"]) for p in pages) / max(len(pages), 1),
                        "empty_pages": sum(len(p["text"]) < 50 for p in pages),
                        "tables": sum(len(p["tables"]) for p in pages), "error": ""}
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("folder")
    args.add_argument("--limit", type=int, default=20)
    args.add_argument("--config", default="config.yaml")
    opts = args.parse_args()
    setup_logging("ERROR")
    files = sorted(str(p) for p in Path(opts.folder).iterdir() if p.suffix.lower() == ".pdf")
    result = compare_parsers(files[: opts.limit])
    result.to_csv("experiments/parser_comparison.csv", index=False)
    print(result.groupby("parser").mean(numeric_only=True).round(1))
    print("Failures:", int((result["error"] != "").sum()))
