"""Polite, resumable scraper for RBI Master Directions."""
import argparse
import datetime as dt
import json
import logging
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from src.config import load_config
from src.logging_setup import setup_logging
from src.schemas import DocumentRecord

log = logging.getLogger(__name__)
_cfg: dict = {}
_robots: dict[str, RobotFileParser] = {}
CIRCULAR_RE = re.compile(r"RBI/(?:[A-Z]+/)?\d{4}-\d{2}/\d+")


def configure(config: dict) -> None:
    """Set the config used by list_circulars and download_pdf."""
    _cfg.clear()
    _cfg.update(config["scraper"])


def _request(url: str) -> requests.Response:
    time.sleep(_cfg["delay_seconds"])
    return requests.get(url, headers={"User-Agent": _cfg["user_agent"]}, timeout=60)


def _allowed(url: str) -> bool:
    parts = urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in _robots:
        resp = _request(root + "/robots.txt")
        rules = RobotFileParser()
        if resp.status_code == 404:
            rules.parse([])
        else:
            resp.raise_for_status()  # cannot read the rules: do not scrape
            rules.parse(resp.text.splitlines())
        _robots[root] = rules
    return _robots[root].can_fetch(_cfg["user_agent"], url)


def _get(url: str) -> requests.Response:
    if not _allowed(url):
        raise PermissionError(f"robots.txt disallows {url}")
    for attempt in range(4):
        try:
            resp = _request(url)
            resp.raise_for_status()
            return resp
        except requests.RequestException as error:
            log.warning("Attempt %d failed for %s: %s", attempt + 1, url, error)
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def parse_listing(html: str, base_url: str) -> list[dict]:
    """Extract metadata from the Master Directions listing table."""
    items, seen, date, department = [], set(), None, ""
    for row in BeautifulSoup(html, "html.parser").find_all("tr"):
        if row.find("tr"):
            continue  # layout wrapper
        text = row.get_text(" ", strip=True)
        links = row.find_all("a", href=True)
        link = next((a for a in links if "viewmasdirections.aspx?id=" in a["href"].lower()), None)
        if link is None:
            try:
                date = dt.datetime.strptime(text, "%b %d, %Y").date()
            except ValueError:
                if text and not links and len(text) < 80:
                    department = text
            continue
        pdf = next((a["href"] for a in links if a["href"].lower().endswith(".pdf")), None)
        url = urljoin(base_url, link["href"])
        if not (pdf and date) or url in seen:
            log.warning("Skipped (duplicate, no PDF or no date): %s", url)
            continue
        seen.add(url)
        title = link.get_text(" ", strip=True)
        effective = re.search(r"Effective from (\w+ \d{1,2}, \d{4})", title)
        status = "in_force"
        if effective:
            start = dt.datetime.strptime(effective[1], "%B %d, %Y").date()
            status = "not_yet_effective" if start > dt.date.today() else status
        items.append({"doc_id": f"RBI-MD-{url.split('=')[-1]}", "title": title,
                      "circular_no": "", "date": date.isoformat(), "department": department,
                      "url": url, "pdf_url": urljoin(base_url, pdf), "status": status})
    return items


def list_circulars(limit: int) -> list[dict]:
    """Return up to limit metadata dicts, spread evenly across the listing."""
    url = urljoin(_cfg["base_url"], _cfg["listing_path"])
    items = parse_listing(_get(url).text, url)
    if not items:
        raise RuntimeError("No documents found; the page layout may have changed")
    if limit >= len(items):
        return items
    return [items[i * len(items) // limit] for i in range(limit)]


def download_pdf(url: str, dest_dir: str) -> str:
    """Download one PDF unless it already exists and return its path."""
    path = Path(dest_dir) / Path(urlsplit(url).path).name
    if path.exists():
        return str(path)
    content = _get(url).content
    if not content.startswith(b"%PDF"):
        raise ValueError(f"Not a PDF: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return str(path)


def run(config: dict) -> None:
    """List, download and append documents.jsonl, skipping saved documents."""
    import pymupdf

    configure(config)
    out = Path(config["paths"]["metadata_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
    done = {json.loads(line)["doc_id"] for line in lines}
    for item in list_circulars(_cfg["max_documents"]):
        if item["doc_id"] in done:
            continue
        pdf_url = item.pop("pdf_url")
        try:
            path = download_pdf(pdf_url, config["paths"]["raw_dir"])
            with pymupdf.open(path) as pdf:
                found = CIRCULAR_RE.search(pdf[0].get_text())
                item["circular_no"] = found[0] if found else item["doc_id"].removeprefix("RBI-")
                record = DocumentRecord(**item, pdf_path=path, num_pages=len(pdf), parser=config["parsing"]["parser"])
        except Exception as error:  # one bad document must not stop the run
            log.error("Failed %s: %s", pdf_url, error)
            continue
        with out.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--config", default="config.yaml")
    args.add_argument("--limit", type=int)
    opts = args.parse_args()
    setup_logging()
    conf = load_config(opts.config)
    if opts.limit:
        conf["scraper"]["max_documents"] = opts.limit
    run(conf)
