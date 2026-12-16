"""Draft candidate questions and build the frozen dataset."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from src.config import load_config
from src.generation.llm import complete
from src.schemas import EvalQuestion

DATASET = Path("src/eval/dataset.json")
CANDIDATES = Path("src/eval/candidates.json")
SYSTEM = ("You write test questions for a Q&A system over Reserve Bank of India documents. "
          "Questions must be specific, self-contained and never mention 'the text' or 'the chunk'. "
          'Reply with only JSON: {"question": "...", "expected_answer": "..."} '
          'or {"skip": true} if no good question exists.')
AMEND = re.compile(r"\b(amend|supersed|repeal|withdraw|substitut)", re.I)


def load_dataset(path: Path = DATASET) -> list[EvalQuestion]:
    """Load and validate dataset questions."""
    return [EvalQuestion(**q) for q in json.loads(path.read_text(encoding="utf-8"))]


def _ask(prompt: str, cfg: dict) -> dict:
    found = re.search(r"\{.*\}", complete(SYSTEM, prompt, cfg, max_tokens=500), re.S)
    return json.loads(found[0]) if found else {"skip": True}


def draft(cfg: dict, counts: dict[str, int], seed: int = 0) -> list[dict]:
    """Draft unverified candidates from chunks."""
    rng = random.Random(seed)
    lines = Path(cfg["paths"]["chunks_file"]).read_text(encoding="utf-8").splitlines()
    chunks = [c for c in map(json.loads, lines) if c["token_count"] >= 150 and not c["text"].startswith("|")]
    titles = sorted({c["title"] for c in chunks})
    out = []
    for kind, n in counts.items():
        pool = [c for c in chunks if kind != "amendment" or AMEND.search(c["text"])]
        for _ in range(n):
            if kind == "multi_doc":
                a, b = rng.sample(pool, 2)
                if a["doc_id"] == b["doc_id"]:
                    continue
                picks = [a, b]
                prompt = ("Write ONE question that needs both passages.\n\n"
                          + "\n\n".join(f"Passage {i}:\n{p['text']}" for i, p in enumerate(picks, 1)))
            elif kind == "unanswerable":
                picks = []
                prompt = ("These documents are indexed:\n" + "\n".join(titles[:60])
                          + "\n\nWrite ONE plausible RBI-related question that none of them answers.")
            else:
                picks = [rng.choice(pool)]
                extra = "Ask whether a rule is still in force or what changed.\n" if kind == "amendment" else ""
                prompt = f"{extra}Write ONE question answerable from this passage:\n\n{picks[0]['text']}"
            reply = _ask(prompt, cfg)
            if reply.get("skip"):
                continue
            out.append({"id": f"c{len(out) + 1:03d}", "type": kind, "question": reply["question"],
                        "expected_answer": reply["expected_answer"],
                        "gold_doc_ids": sorted({p["doc_id"] for p in picks}),
                        "gold_pages": sorted({p["page"] for p in picks}),
                        "answerable": kind != "unanswerable", "split": "dev", "verified": False})
    return out


def build(candidates: list[dict], existing: list[dict]) -> list[dict]:
    """Add verified candidates to the dataset. Existing questions are frozen."""
    frozen = {q["question"] for q in existing}
    merged = list(existing)
    for q in candidates:
        if not q.get("verified") or q["question"] in frozen:
            continue
        q = {**q, "id": f"q{len(merged) + 1:03d}"}
        q["split"] = "holdout" if int(hashlib.sha256(q["question"].encode()).hexdigest(), 16) % 5 == 0 else "dev"
        EvalQuestion(**q)  # validate
        merged.append(q)
    return merged


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("command", choices=("draft", "build"))
    args.add_argument("--factual", type=int, default=0)
    args.add_argument("--multi-doc", type=int, default=0)
    args.add_argument("--amendment", type=int, default=0)
    args.add_argument("--unanswerable", type=int, default=0)
    args.add_argument("--config", default="config.yaml")
    opts = args.parse_args()
    conf = load_config(opts.config)
    if opts.command == "draft":
        wanted = {"factual": opts.factual, "multi_doc": opts.multi_doc,
                  "amendment": opts.amendment, "unanswerable": opts.unanswerable}
        CANDIDATES.write_text(json.dumps(draft(conf, wanted), indent=2), encoding="utf-8")
        print(f"Wrote {CANDIDATES}. Check each against the PDF, fix it, then set verified to true.")
    else:
        old = json.loads(DATASET.read_text(encoding="utf-8")) if DATASET.exists() else []
        new = build(json.loads(CANDIDATES.read_text(encoding="utf-8")), old)
        DATASET.write_text(json.dumps(new, indent=2), encoding="utf-8")
        for kind in ("factual", "multi_doc", "amendment", "unanswerable"):
            print(kind, sum(q["type"] == kind for q in new), "(target 40/20/20/20)")
        print("holdout", sum(q["split"] == "holdout" for q in new), "(target 20)")
