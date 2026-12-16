"""Produce a template for labelling the worst failures by hand."""
import argparse
import json
from pathlib import Path

from src.eval.dataset import load_dataset
from src.eval.run_eval import worst


def hint(record: dict, gold) -> str:
    """Suggest a failure category. A guess to check by hand, not a label."""
    docs = {d for d, _, _ in record["retrieved"]}
    if record["answerable"] and not record.get("hit5"):
        if not docs & set(gold.gold_doc_ids):
            return "retrieval (gold document not retrieved)"
        return "chunking or parsing (right document, wrong page)"
    if record.get("faith", 1) < 0.8:
        return "generation (unsupported claims)"
    if "refusal_ok" in record and not record["refusal_ok"]:
        return "generation or threshold (refusal wrong)"
    return "unclear"


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("run_file")
    args.add_argument("--n", type=int, default=20)
    opts = args.parse_args()
    gold = {q.id: q for q in load_dataset()}
    records = [json.loads(l) for l in Path(opts.run_file).read_text(encoding="utf-8").splitlines()]
    out = ["# Error analysis", "", "Label each as parsing, chunking, retrieval or generation after reading the PDF page.", ""]
    for r in worst(records, opts.n):
        q = gold[r["id"]]
        out += [f"## {r['id']} ({r['type']}): {r['question']}", f"- Gold: {q.gold_doc_ids} pages {q.gold_pages}",
                f"- Retrieved: {r['retrieved']}", f"- Hint (unverified): {hint(r, q)}", "- Label: ", ""]
    Path("experiments/error_analysis.md").write_text("\n".join(out), encoding="utf-8")
    print("Wrote experiments/error_analysis.md")
