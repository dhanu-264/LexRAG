
"""Retrieve, apply fallback, call Groq and validate citations."""
import logging
import time

from openai import OpenAI, OpenAIError

from src.config import load_secrets
from src.generation.citations import (
    extract_citations,
    strip_invalid,
)
from src.generation.prompts import (
    SYSTEM_PROMPT,
    USER_TEMPLATE,
    context_blocks,
)
from src.retrieval.hybrid import retrieve
from src.schemas import NOT_FOUND, AnswerResponse

log = logging.getLogger(__name__)

LAST_USAGE: dict = {"input_tokens": 0, "output_tokens": 0}


class LLMError(Exception):
    """The LLM call failed or returned an unusable response."""


def _llm_stream(prompt: str, cfg: dict):
    g = cfg["generation"]

    if g["provider"] != "groq":
        raise LLMError(f"Unsupported provider: {g['provider']}")

    key = load_secrets(("GROQ_API_KEY",))["GROQ_API_KEY"]

    try:
        client = OpenAI(
            api_key=key,
            base_url="https://api.groq.com/openai/v1",
        )

        stream = client.chat.completions.create(
            model=g["model"],
            max_tokens=g["max_tokens"],
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            stream=True,
        )

        reason = None

        for chunk in stream:
            if not chunk.choices:
                continue

            choice = chunk.choices[0]

            if choice.delta.content:
                yield choice.delta.content

            if choice.finish_reason:
                reason = choice.finish_reason

        if reason != "stop":
            raise LLMError(
                f"Incomplete response (finish_reason={reason})"
            )

    except OpenAIError as error:
        raise LLMError(
            f"Groq request failed: {type(error).__name__}: {error}"
        ) from error


def answer_stream(
    question: str,
    cfg: dict,
    filters: dict | None = None,
    hits: list[dict] | None = None,
):
    """Yield text deltas, then the final answer response dict."""
    start = time.perf_counter()
    mode = cfg["retrieval"]["mode"]

    LAST_USAGE.update(input_tokens=0, output_tokens=0)

    hits = retrieve(question, cfg, filters) if hits is None else hits
    text, sources = "", []

    weak = not hits or (
        mode == "hybrid_rerank"
        and hits[0]["score"] < cfg["retrieval"]["min_rerank_score"]
    )

    if not weak:
        prompt = USER_TEMPLATE.format(
            context_blocks=context_blocks(hits),
            question=question,
        )

        for delta in _llm_stream(prompt, cfg):
            text += delta
            yield delta

        chunks = [h["chunk"] for h in hits]

        # Diagnostic: inspect the exact model output before validation.
        log.warning(
            "RAW LLM ANSWER BEFORE CITATION VALIDATION:\n%s",
            text,
        )

        extracted = extract_citations(text)
        log.warning(
            "EXTRACTED CITATIONS: %s",
            extracted,
        )

        available = sorted({
            (c["circular_no"], c["page"])
            for c in chunks
        })
        log.warning(
            "AVAILABLE RETRIEVED CITATIONS: %s",
            available,
        )

        text, valid = strip_invalid(text, chunks)

        log.warning(
            "VALID CITATIONS AFTER CHECK: %s",
            valid,
        )

        if NOT_FOUND not in text:
            for number, page in dict.fromkeys(valid):
                hit = next(
                    h for h in hits
                    if (
                        h["chunk"]["circular_no"],
                        h["chunk"]["page"],
                    ) == (number, page)
                )

                c = hit["chunk"]

                sources.append({
                    "circular_no": number,
                    "title": c["title"],
                    "page": page,
                    "snippet": c["text"][:300],
                    "url": c["url"],
                    "score": hit["score"],
                })

            if not sources:
                log.warning(
                    "Answer had no valid citation; refusing"
                )

    yield AnswerResponse(
        question=question,
        answer=text if sources else NOT_FOUND,
        found=bool(sources),
        sources=sources,
        latency_ms=int(
            (time.perf_counter() - start) * 1000
        ),
        mode=mode,
    ).model_dump()


def answer(
    question: str,
    cfg: dict,
    filters: dict | None = None,
    hits: list[dict] | None = None,
) -> dict:
    """Return the final answer response."""
    *_, final = answer_stream(question, cfg, filters, hits)
    return final
