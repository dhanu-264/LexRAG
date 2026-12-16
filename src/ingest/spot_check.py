"""Write random chunks to a file for side-by-side checking against the PDFs."""
import argparse
import json
import random
from pathlib import Path

from src.config import load_config


def report(chunks: list[dict], n: int = 10, seed: int = 0) -> str:
    """Return a markdown report of n random chunks."""
    picked = random.Random(seed).sample(chunks, min(n, len(chunks)))
    return "\n\n".join(f"## {c['doc_id']}, page {c['page']}\n{c['title']}\n{c['url']}\n\n{c['text']}"
                       for c in picked)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--config", default="config.yaml")
    cfg = load_config(args.parse_args().config)
    lines = Path(cfg["paths"]["chunks_file"]).read_text(encoding="utf-8").splitlines()
    Path("experiments/spot_check.md").write_text(report([json.loads(l) for l in lines]), encoding="utf-8")
