"""Command line: build indexes, ask questions, log a retrieval run."""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

from src.config import load_config
from src.generation.answer import answer
from src.logging_setup import setup_logging
from src.retrieval import bm25, vector
from src.retrieval.hybrid import retrieve


def log_run(cfg: dict, label: str, questions: list[dict]) -> None:
    """Append hit@5 and MRR on the gate questions to results.csv."""
    ranks = []
    for q in questions:
        hits = retrieve(q["question"], cfg)[:5]
        ranks.append(next((h["rank"] for h in hits if h["chunk"]["doc_id"] == q["doc_id"]
                           and abs(h["chunk"]["page"] - q["page"]) <= 1), 0))
    n = len(ranks)
    row = {"date": dt.date.today().isoformat(), "label": label, "mode": cfg["retrieval"]["mode"],
           "split": "gate", "n": n, "hit5": round(sum(r > 0 for r in ranks) / n, 3),
           "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
           "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]}
    path = Path(cfg["paths"]["experiments_file"])
    with path.open(encoding="utf-8") as handle:
        fields = next(csv.reader(handle))
    with path.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fields).writerow(row)
    print(row)


def main() -> None:
    """Entry point."""
    args = argparse.ArgumentParser()
    args.add_argument("question", nargs="?")
    args.add_argument("--index", action="store_true")
    args.add_argument("--log", metavar="LABEL")
    args.add_argument("--mode", choices=("vector", "hybrid", "hybrid_rerank"))
    args.add_argument("--date-from")
    args.add_argument("--date-to")
    args.add_argument("--config", default="config.yaml")
    opts = args.parse_args()
    setup_logging()
    cfg = load_config(opts.config)
    if opts.mode:
        cfg["retrieval"]["mode"] = opts.mode
    bm25.configure(cfg)
    if opts.index:
        lines = Path(cfg["paths"]["chunks_file"]).read_text(encoding="utf-8").splitlines()
        chunks = [json.loads(line) for line in lines]
        vector.build_index(chunks, cfg)
        bm25.build_index(chunks)
        print(f"Indexed {len(chunks)} chunks")
    if opts.log:
        log_run(cfg, opts.log, json.loads(Path("data/gate_questions.json").read_text(encoding="utf-8")))
    if opts.question:
        retrieve("warm up", cfg)  # load models outside the latency timer
        result = answer(opts.question, cfg, {"date_from": opts.date_from, "date_to": opts.date_to})
        print(result["answer"])
        for source in result["sources"]:
            print(f"- {source['circular_no']}, p.{source['page']}: {source['url']}")
        print(f"{result['latency_ms']} ms, mode {result['mode']}")


if __name__ == "__main__":
    main()
