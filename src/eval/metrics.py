"""Evaluation metrics."""
import json
import re

from src.generation.llm import complete

JUDGE_SYSTEM = ("You check whether an answer is supported by its context. Split the answer into "
                "factual claims. Count the claims fully supported by the context. Reply with only "
                'JSON: {"claims": <int>, "supported": <int>}')


def _match(chunk: dict, gold_doc_ids: list[str], gold_pages: list[int]) -> bool:
    return chunk["doc_id"] in gold_doc_ids and any(abs(chunk["page"] - p) <= 1 for p in gold_pages)


def hit_at_k(results: list[dict], gold_doc_ids: list[str], gold_pages: list[int], k: int = 5) -> bool:
    """True if any top-k chunk matches a gold document and a gold page (within one page)."""
    return any(_match(r["chunk"], gold_doc_ids, gold_pages) for r in results[:k])


def reciprocal_rank(results: list[dict], gold_doc_ids: list[str], gold_pages: list[int]) -> float:
    """1 / rank of the first matching chunk, or 0.0."""
    for rank, r in enumerate(results, 1):
        if _match(r["chunk"], gold_doc_ids, gold_pages):
            return 1 / rank
    return 0.0


def refusal_correct(response: dict, answerable: bool) -> bool:
    """True if found == answerable."""
    return response["found"] == answerable


def _judge(system: str, prompt: str, cfg: dict) -> str:
    return complete(system, prompt, cfg, model=cfg["generation"].get("judge_model"), max_tokens=300)


def faithfulness(response: dict, chunks: list[dict], cfg: dict) -> float:
    """Share of answer claims supported by the retrieved context (LLM judge, fixed prompt)."""
    context = "\n\n".join(f"[{c['circular_no']}, p.{c['page']}]\n{c['text']}" for c in chunks)
    reply = _judge(JUDGE_SYSTEM, f"Context:\n{context}\n\nAnswer:\n{response['answer']}", cfg)
    found = re.search(r"\{.*\}", reply, re.S)
    if not found:
        raise ValueError(f"Judge reply was not JSON: {reply[:100]}")
    data = json.loads(found[0])
    return data["supported"] / data["claims"] if data["claims"] else 0.0
