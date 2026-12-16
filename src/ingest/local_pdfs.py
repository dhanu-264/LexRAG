
"""Create documents.jsonl from manually downloaded official RBI PDFs."""
import argparse
import json
import logging
import re
from pathlib import Path

import pymupdf

from src.config import load_config
from src.logging_setup import setup_logging
from src.schemas import DocumentRecord

log = logging.getLogger(__name__)


def run(config: dict) -> None:
    raw_dir = Path(config["paths"]["raw_dir"]).resolve()
    metadata_file = Path(config["paths"]["metadata_file"])
    manifest = raw_dir / "manifest.jsonl"

    if not manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest}")

    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    records = []
    seen = set()

    for line_no, line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue

        try:
            item = json.loads(line)
            filename = item.pop("filename")
            pdf_path = (raw_dir / filename).resolve()

            if raw_dir not in pdf_path.parents:
                raise ValueError("PDF must be inside data/raw")

            if not pdf_path.is_file():
                raise FileNotFoundError(f"PDF not found: {pdf_path}")

            with pymupdf.open(pdf_path) as pdf:
                if len(pdf) == 0:
                    raise ValueError("PDF has no pages")

                record = DocumentRecord(
                    **item,
                    doc_id="RBI-" + re.sub(
                        r"[^A-Z0-9]+", "-", item["circular_no"].upper()
                    ).strip("-"),
                    pdf_path=str(pdf_path),
                    num_pages=len(pdf),
                    parser=config["parsing"]["parser"],
                )

            records.append(record)
            log.info("Validated %s (%d pages)", filename, record.num_pages)

        except Exception as error:
            raise ValueError(
                f"Manifest line {line_no}: {error}"
            ) from error

    if not records:
        raise ValueError("No PDF records found in manifest")

    with metadata_file.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(record.model_dump_json() + "\n")

    log.info("Wrote %d document records to %s", len(records), metadata_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    setup_logging()
    run(load_config(args.config))
