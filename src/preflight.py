"""One-paste setup report: python -m src.preflight"""
import importlib
import os
import sys
from pathlib import Path

import requests

from src.config import ConfigError, load_config

PACKAGES = ("fastapi", "pymupdf", "pdfplumber", "tiktoken", "sentence_transformers", "qdrant_client",
            "rank_bm25", "openai", "streamlit", "pandas", "bs4", "pytest")


def check(name: str, fn) -> None:
    """Print OK or the failure reason for one check."""
    try:
        print(f"OK    {name}: {fn() or ''}")
    except Exception as error:
        print(f"FAIL  {name}: {type(error).__name__}: {str(error)[:150]}")


def main() -> None:
    """Run all checks."""
    print(f"Python {sys.version.split()[0]} (the guide targets 3.11)")
    for package in PACKAGES:
        check(f"import {package}", lambda p=package: importlib.import_module(p).__name__ and "")
    cfg = {}

    def config() -> str:
        cfg.update(load_config())
        agent = cfg["scraper"]["user_agent"]
        if "you@example.com" in agent:
            raise ConfigError("put your real email in scraper.user_agent")
        return agent

    check("config.yaml", config)
    from dotenv import load_dotenv

    load_dotenv()
    check("GROQ_API_KEY set", lambda: bool(os.getenv("GROQ_API_KEY")) or (_ for _ in ()).throw(
        ValueError("empty; needed from Phase 2 onward")))
    if cfg:
        base = cfg["scraper"]["base_url"]
        headers = {"User-Agent": cfg["scraper"]["user_agent"]}
        check("RBI robots.txt", lambda: f"HTTP {requests.get(base + '/robots.txt', headers=headers, timeout=30).status_code}")
        check("RBI listing page", lambda: f"HTTP {requests.get(base + cfg['scraper']['listing_path'], headers=headers, timeout=30).status_code}")
        check("Qdrant", lambda: f"HTTP {requests.get(cfg['vector_store']['url'], timeout=5).status_code}")
        for key in ("metadata_file", "chunks_file"):
            path = Path(cfg["paths"][key])
            print(f"INFO  {key}: {sum(1 for _ in path.open(encoding='utf-8')) if path.exists() else 'not created yet'} lines")


if __name__ == "__main__":
    main()
