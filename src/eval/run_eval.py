"""Run the benchmark for one configuration and log it."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import statistics
import sys
from pathlib import Path

import yaml

from src.config import load_config
from src.eval import metrics
from src.eval.dataset import DATASET, load_dataset
from src.generation import answer as answer_module
from src.logging_setup import setup_logging
from src.retrieval.hybrid import retrieve


def config_hash(cfg: dict) -> str:
    """Short hash of the full config."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def holdout_used(path: Path, digest: str) -> bool:
    """True if a holdout or all run with this config hash is already logged."""
    if not path.exists():
        return False
    with path.open(encoding="utf-8") as handle:
        return any(r["config_hash"] == digest and r["split"] in ("holdout", "all") for r in csv.DictReader(handle))


def mean(values: list[float]) -> float | None:
    """Mean rounded to 3 places, or None when empty."""
    return round(sum(values) / len(values), 3) if values else None


def evaluate(cfg: dict, questions: list, use_llm: bool) -> list[dict]:
    """Run each question and return one record per question."""
    records = []
    for q in questions:
        hits = retrieve(q.question, cfg)
        rec = {"id": q.id, "type": q.type, "question": q.question, "answerable": q.answerable,
               "retrieved": [[h["chunk"]["doc_id"], h["chunk"]["page"], round(h["score"], 3)] for h in hits]}
        if q.answerable:
            rec["hit5"] = metrics.hit_at_k(hits, q.gold_doc_ids, q.gold_pages)
            rec["rr"] = metrics.reciprocal_rank(hits, q.gold_doc_ids, q.gold_pages)
        if use_llm:
            resp = answer_module.answer(q.question, cfg, hits=hits)
            rec |= {"response": resp, "refusal_ok": metrics.refusal_correct(resp, q.answerable),
                    "latency_ms": resp["latency_ms"],
                    "tokens": answer_module.LAST_USAGE["input_tokens"] + answer_module.LAST_USAGE["output_tokens"]}
            if q.answerable and resp["found"]:
                rec["faith"] = metrics.faithfulness(resp, [h["chunk"] for h in hits], cfg)
        records.append(rec)
    return records


def summarize(records: list[dict]) -> dict:
    """Aggregate per-question records."""
    answerable = [r for r in records if r["answerable"]]
    refuse = [r for r in records if not r["answerable"] and "refusal_ok" in r]
    latencies = [r["latency_ms"] for r in records if "latency_ms" in r]
    return {"n": len(records), "hit5": mean([r["hit5"] for r in answerable]),
            "mrr": mean([r["rr"] for r in answerable]),
            "faithfulness": mean([r["faith"] for r in records if "faith" in r]),
            "refusal_acc": mean([r["refusal_ok"] for r in refuse]),
            "median_latency_ms": int(statistics.median(latencies)) if latencies else None,
            "avg_tokens": mean([r["tokens"] for r in records if "tokens" in r])}


def worst(records: list[dict], n: int = 10) -> list[dict]:
    """Questions with the lowest mean score."""
    def score(r: dict) -> float:
        parts = [r.get("rr"), r.get("faith"), None if "refusal_ok" not in r else float(r["refusal_ok"])]
        parts = [p for p in parts if p is not None]
        return sum(parts) / len(parts) if parts else 1.0
    return sorted(records, key=score)[:n]


def main() -> None:
    """Entry point."""
    args = argparse.ArgumentParser()
    args.add_argument("--mode", required=True, choices=("vector", "hybrid", "hybrid_rerank"))
    args.add_argument("--split", required=True, choices=("dev", "holdout", "all"))
    args.add_argument("--label", required=True)
    args.add_argument("--notes", default="")
    args.add_argument("--no-llm", action="store_true", help="retrieval metrics only")
    args.add_argument("--force", action="store_true")
    args.add_argument("--set", action="append", default=[], help="override, e.g. retrieval.rerank_top_k=3")
    args.add_argument("--dataset", default=str(DATASET))
    args.add_argument("--config", default="config.yaml")
    opts = args.parse_args()
    setup_logging()
    cfg = load_config(opts.config)
    cfg["retrieval"]["mode"] = opts.mode
    for item in opts.set:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        cfg[section][name] = yaml.safe_load(value)
    digest = config_hash(cfg)
    results = Path(cfg["paths"]["experiments_file"])
    if opts.split != "dev" and holdout_used(results, digest) and not opts.force:
        sys.exit("The holdout set was already run with this config. Use --force to repeat it.")
    questions = [q for q in load_dataset(Path(opts.dataset)) if q.verified
                 and opts.split in ("all", q.split)]
    if not questions:
        sys.exit("No verified questions for this split.")
    records = evaluate(cfg, questions, not opts.no_llm)
    runs = results.parent / "runs"
    runs.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    (runs / f"{stamp}_{opts.label}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    s = summarize(records)
    row = {"date": dt.date.today().isoformat(), "label": opts.label, "mode": opts.mode, "split": opts.split,
           "n": s["n"], "hit5": s["hit5"], "mrr": s["mrr"], "faithfulness": s["faithfulness"],
           "refusal_acc": s["refusal_acc"], "median_latency_ms": s["median_latency_ms"],
           "config_hash": digest, "notes": opts.notes}
    with results.open(encoding="utf-8") as handle:
        fields = next(csv.reader(handle))
    with results.open("a", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fields).writerow(row)
    print("| " + " | ".join(row) + " |\n|" + "---|" * len(row))
    print("| " + " | ".join(str(v) for v in row.values()) + f" |\nAverage tokens per question: {s['avg_tokens']}")
    print("\nWorst 10 questions:")
    for r in worst(records):
        print(f"- {r['id']} ({r['type']}): {r['question']}")


if __name__ == "__main__":
    main()
