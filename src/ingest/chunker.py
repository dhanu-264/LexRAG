"""Section-aware chunking."""
import argparse
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from src.config import load_config
from src.logging_setup import setup_logging
from src.schemas import ChunkRecord, DocumentRecord

log = logging.getLogger(__name__)
HEADING = re.compile(r"^(chapter\b|annex(ure)?\b|\d{1,2}\.\s+[A-Z])", re.I)
CLAUSE = re.compile(r"^(chapter\b|annex(ure)?\b|\d+(\.\d+)+\s|\d{1,3}\.\s|\([a-z0-9]{1,4}\)\s|[A-Z]\.\s)", re.I)


@lru_cache
def _encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count cl100k_base tokens."""
    return len(_encoder().encode(text))


def _split(text: str, budget: int) -> list[str]:
    """Split oversized text between lines, or between words for long lines."""
    units = []
    for line in text.split("\n"):
        units += [line] if count_tokens(line) <= budget else line.split()
    pieces, current = [], ""
    for unit in units:
        joined = f"{current} {unit}".strip()
        if current and count_tokens(joined) > budget:
            pieces.append(current)
            joined = unit
        current = joined
    return pieces + [current] if current else pieces


def _split_table(table: str, budget: int) -> list[str]:
    """Split a large table between rows and repeat its header."""
    if count_tokens(table) <= budget:
        return [table]
    lines = table.split("\n")
    header = "\n".join(lines[:2])
    pieces, current = [], header
    for row in lines[2:]:
        if current != header and count_tokens(f"{current}\n{row}") > budget:
            pieces.append(current)
            current = header
        current = f"{current}\n{row}"
    pieces.append(current)
    if any(count_tokens(p) > budget for p in pieces):
        log.warning("A table row or header exceeds the limit; splitting inside it")
        pieces = [s for p in pieces for s in _split(p, budget)]
    return pieces


def _blocks(pages: list[dict], budget: int) -> list[tuple[int, str, str, bool]]:
    """Return (page, section, text, is_table) blocks."""
    blocks, section = [], ""
    for page in pages:
        buffer, table = [], False

        def flush() -> None:
            text = "\n".join(buffer).strip()
            if text:
                split = _split_table if table else _split
                blocks.extend((page["page"], section, p, table) for p in split(text, budget))
            buffer.clear()

        for line in page["text"].split("\n"):
            is_row = line.startswith("|")
            if is_row != table or (not is_row and CLAUSE.match(line.strip())):
                flush()
                table = is_row
            if not is_row and HEADING.match(line.strip()):
                section = line.strip()[:120]
            buffer.append(line)
        flush()
    return blocks


def _tail(text: str, tokens: int) -> str:
    kept: list[str] = []
    for word in reversed(text.split()):
        if count_tokens(" ".join([word, *kept])) > tokens:
            break
        kept.insert(0, word)
    return " ".join(kept)


def chunk_document(doc: dict, pages: list[dict], cfg: dict) -> list[dict]:
    """Return chunk records for one document."""
    c = cfg["chunking"]
    maximum, overlap = c["max_tokens"], c["overlap_tokens"]
    groups: list[list[tuple]] = []
    current: list[tuple] = []
    for block in _blocks(pages, maximum - overlap - 2):
        text = "\n".join(b[2] for b in [*current, block])
        new_page = current and block[0] != current[-1][0]
        if current and (count_tokens(text) > maximum - overlap - 2
                        or (new_page and count_tokens("\n".join(b[2] for b in current)) >= c["min_tokens"])):
            groups.append(current)
            current = []
        current.append(block)
    if current:
        groups.append(current)

    chunks, per_page, previous = [], {}, None
    for group in groups:
        page, section = group[0][0], group[0][1]
        text = "\n".join(b[2] for b in group)
        if previous and not previous[3] and overlap:
            joined = f"{_tail(previous[2], overlap)}\n{text}"
            if count_tokens(joined) <= maximum:
                text = joined
        previous = group[-1]
        per_page[page] = per_page.get(page, 0) + 1
        record = ChunkRecord(
            chunk_id=f"{doc['doc_id']}::p{page}::c{per_page[page]}", page=page,
            section=section, text=text, token_count=count_tokens(text),
            status=doc.get("status", "in_force"),
            **{k: doc[k] for k in ("doc_id", "title", "circular_no", "date", "url")})
        chunks.append(record.model_dump(mode="json"))
    return chunks


def run(config: dict) -> None:
    """Parse and chunk every document and write chunks.jsonl."""
    from src.ingest.parser import parse_pdf

    source = Path(config["paths"]["metadata_file"])
    target = Path(config["paths"]["chunks_file"])
    total = 0
    with target.open("w", encoding="utf-8") as out:
        for line in source.read_text(encoding="utf-8").splitlines():
            doc = DocumentRecord.model_validate_json(line).model_dump(mode="json")
            try:
                chunks = chunk_document(doc, parse_pdf(doc["pdf_path"], config["parsing"]["parser"]), config)
            except Exception as error:
                log.error("Failed %s: %s", doc["doc_id"], error)
                continue
            out.writelines(json.dumps(ch, ensure_ascii=False) + "\n" for ch in chunks)
            total += len(chunks)
    log.info("Wrote %d chunks to %s", total, target)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--config", default="config.yaml")
    setup_logging()
    run(load_config(args.parse_args().config))
