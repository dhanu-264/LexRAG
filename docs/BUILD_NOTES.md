# LexRAG
Cited Q&A over RBI circulars. Status: Phase 0.

## Setup (Python 3.11)
    python3.11 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env
    pytest

## Deviations from the build guide
- results.csv uses the evaluation spec's columns, not the shorter Day 1 list (the two conflict).
- Added src/config.py, src/schemas.py, src/logging_setup.py (spec and Phase 0 prompt require them).
- EvalQuestion has a `verified` field (required by the dataset rules).

## Phase 1 run order
    python -m src.ingest.scraper --limit 20
    pip install "unstructured[pdf]"      # only for the comparison
    python -m src.ingest.parser data/raw
    python -m src.ingest.chunker
    python -m src.ingest.spot_check      # writes experiments/spot_check.md
    # copy data/gate_questions.example.json to data/gate_questions.json and write 10 questions
    python -m src.ingest.prototype_gate

Full corpus: run the scraper without --limit, then the chunker again.

## Phase 1 deviations
- Corpus is current Master Directions; added `status` to documents and chunks. Withdrawn circulars are not collected yet.
- chunking.max_tokens lowered to 450; added scraper.listing_path.
- A table larger than the limit is split between rows, repeating its header.
- The prototype gate searches in memory (Qdrant arrives in Phase 2).

## Phase 2 run order
Built before the Phase 1 gate passed; treat as unproven until it does.

    docker run -p 6333:6333 qdrant/qdrant      # in a second terminal
    python -m src.cli --index
    python -m src.cli --log baseline --mode vector   # first
    python -m src.cli --log hybrid --mode hybrid
    python -m src.cli --log rerank --mode hybrid_rerank
    python -m src.cli "your question"          # needs ANTHROPIC_API_KEY in .env

## Phase 2 deviations
- temperature removed (claude-sonnet-5-5 returns 400 for 0.0); added thinking and effort settings.
- An answer with no valid citation is refused.
- The score threshold applies only in hybrid_rerank mode (other scores are on different scales).
- Withdrawn documents are excluded from search. No document-type filter: the corpus has one type.
- Added src/cli.py and src/retrieval/common.py; added paths.bm25_file.

## Phase 3 run order
    python -m src.eval.dataset draft --factual 60 --multi-doc 30 --amendment 30 --unanswerable 30
    # open src/eval/candidates.json: check every question, answer and page against the PDF, fix, set "verified": true
    # also add 20 questions written by someone else (copy the same fields)
    python -m src.eval.dataset build
    python -m src.eval.run_eval --mode vector --split dev --label baseline
    python -m src.eval.run_eval --mode hybrid --split dev --label hybrid
    python -m src.eval.run_eval --mode hybrid_rerank --split dev --label hybrid_rerank
    python -m src.eval.error_analysis experiments/runs/<file>.jsonl
Retrieval-only runs: add --no-llm. Override a setting for one run: --set retrieval.min_rerank_score=0.3.
Chunk-size experiments need a new chunks.jsonl and --index, one size at a time.

## Phase 3 notes
- Faithfulness is an LLM judge (generation.judge_model), not RAGAS; it covers answers that were not refused.
- Hit@5 and MRR count only answerable questions. Multi-document questions count as a hit if any gold document and page appears.
- Average tokens per question comes from a module-level counter, so do not run evaluations in parallel.
- Drafts are only suggestions. Never edit a question after seeing a model's output on it.
