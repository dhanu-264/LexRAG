"""Day-2 gate: is the right document and page in the top 5?"""
import argparse
import json
from pathlib import Path

from src.config import load_config


def embed_text(chunk: dict) -> str:
    """Text sent to the embedding model."""
    return f"{chunk['title']} | {chunk['section']}\n{chunk['text']}"


def score(questions: list[dict], chunks: list[dict], vectors, query_vectors) -> list[bool]:
    """Return a pass flag per question, using normalised vectors."""
    results = []
    for question, query in zip(questions, query_vectors):
        top = (vectors @ query).argsort()[::-1][:5]
        results.append(any(chunks[i]["doc_id"] == question["doc_id"]
                           and chunks[i]["page"] == question["page"] for i in top))
    return results


def main() -> None:
    """Run the gate from the command line."""
    from sentence_transformers import SentenceTransformer

    args = argparse.ArgumentParser()
    args.add_argument("--questions", default="data/gate_questions.json")
    args.add_argument("--config", default="config.yaml")
    opts = args.parse_args()
    cfg = load_config(opts.config)
    chunks = [json.loads(l) for l in Path(cfg["paths"]["chunks_file"]).read_text(encoding="utf-8").splitlines()]
    questions = json.loads(Path(opts.questions).read_text(encoding="utf-8"))
    model = SentenceTransformer(cfg["embedding"]["model"])
    texts = [embed_text(c) for c in chunks]
    long = sum(len(model.tokenizer(t)["input_ids"]) > model.max_seq_length for t in texts)
    vectors = model.encode(texts, batch_size=cfg["embedding"]["batch_size"], normalize_embeddings=True)
    queries = model.encode([q["question"] for q in questions], normalize_embeddings=True)
    results = score(questions, chunks, vectors, queries)
    for question, ok in zip(questions, results):
        print("PASS" if ok else "FAIL", question["question"])
    print(f"Passed {sum(results)} of {len(results)} (gate: 7 of 10)")
    print(f"Chunks truncated by the embedding model: {long} of {len(chunks)}")


if __name__ == "__main__":
    main()
