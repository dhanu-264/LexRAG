import csv
import json

import pytest

from src.eval import metrics, run_eval
from src.eval.dataset import build
from src.generation import answer as answer_module
from tests.conftest import make_chunk

HITS = [{"chunk": make_chunk(2, "x"), "rank": 1}, {"chunk": {**make_chunk(1, "y"), "page": 5}, "rank": 2}]


def test_metrics():
    assert metrics.hit_at_k(HITS, ["D1"], [4]) and not metrics.hit_at_k(HITS, ["D1"], [9])
    assert metrics.reciprocal_rank(HITS, ["D1"], [5]) == 0.5
    assert metrics.reciprocal_rank(HITS, ["D7"], [1]) == 0.0
    assert metrics.refusal_correct({"found": False}, False)


def test_faithfulness_parses_judge(monkeypatch):
    monkeypatch.setattr(metrics, "_judge", lambda s, p, c: 'Sure: {"claims": 4, "supported": 3}')
    assert metrics.faithfulness({"answer": "a"}, [make_chunk(1, "x")], {}) == 0.75


def test_build_freezes_and_skips_unverified():
    cand = [{"id": "c1", "type": "unanswerable", "question": "Q1", "expected_answer": "-", "gold_doc_ids": [],
             "gold_pages": [], "answerable": False, "split": "dev", "verified": True},
            {"id": "c2", "type": "unanswerable", "question": "Q2", "expected_answer": "-", "gold_doc_ids": [],
             "gold_pages": [], "answerable": False, "split": "dev", "verified": False}]
    first = build(cand, [])
    assert [q["question"] for q in first] == ["Q1"]
    assert build(cand, first) == first


def test_run_eval_and_holdout_guard(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(answer_module, "_llm_stream", lambda p, c: iter(["Limit [RBI/2025-26/4, p.1]."]))
    monkeypatch.setattr(metrics, "_judge", lambda s, p, c: '{"claims": 1, "supported": 1}')
    cfg["retrieval"]["mode"] = "hybrid_rerank"
    questions = [
        {"id": "q1", "type": "factual", "question": "gold loan limit", "expected_answer": "x",
         "gold_doc_ids": ["D4"], "gold_pages": [1], "answerable": True, "split": "holdout", "verified": True},
        {"id": "q2", "type": "unanswerable", "question": "weather tomorrow", "expected_answer": "-",
         "gold_doc_ids": [], "gold_pages": [], "answerable": False, "split": "holdout", "verified": True}]
    from src.schemas import EvalQuestion
    records = run_eval.evaluate(cfg, [EvalQuestion(**q) for q in questions], True)
    summary = run_eval.summarize(records)
    assert summary["hit5"] == 1.0 and summary["refusal_acc"] == 1.0 and summary["faithfulness"] == 1.0
    log = tmp_path / "results.csv"
    log.write_text("date,label,mode,split,n,hit5,mrr,faithfulness,refusal_acc,median_latency_ms,config_hash,notes\n"
                   "d,l,m,holdout,2,1,1,1,1,1,abc,\n")
    assert run_eval.holdout_used(log, "abc") and not run_eval.holdout_used(log, "zzz")
