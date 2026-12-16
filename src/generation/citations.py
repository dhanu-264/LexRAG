
"""Citation parsing and validation."""
import re
import unicodedata


CITATION = re.compile(
    r"(?:\[|【)"
    r"\s*([^【】\[\],]+?)"
    r"\s*,\s*p\.\s*(\d+)\s*"
    r"(?:\]|】)"
)


def normalize_circular_no(value: str) -> str:
    """Normalize Unicode hyphens and other compatibility characters."""
    value = unicodedata.normalize("NFKC", value)

    # Convert common Unicode dash and hyphen variants to ASCII hyphen.
    value = re.sub(r"[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]", "-", value)

    return value.strip()


def extract_citations(answer_text: str) -> list[tuple[str, int]]:
    """Return normalized (circular_no, page) pairs."""
    return [
        (normalize_circular_no(match.group(1)), int(match.group(2)))
        for match in CITATION.finditer(answer_text)
    ]


def validate_citations(
    citations: list[tuple[str, int]],
    chunks: list[dict],
) -> list[bool]:
    """Say whether each citation matches a retrieved chunk."""
    real = {
        (normalize_circular_no(c["circular_no"]), c["page"])
        for c in chunks
    }

    return [citation in real for citation in citations]


def strip_invalid(
    answer_text: str,
    chunks: list[dict],
) -> tuple[str, list[tuple[str, int]]]:
    """Remove invented citations and return text and valid citations."""
    real = {
        (normalize_circular_no(c["circular_no"]), c["page"])
        for c in chunks
    }

    valid = [
        citation
        for citation in extract_citations(answer_text)
        if citation in real
    ]

    text = CITATION.sub(
        lambda match: (
            match.group(0)
            if (
                normalize_circular_no(match.group(1)),
                int(match.group(2)),
            ) in real
            else ""
        ),
        answer_text,
    )

    return text.strip(), valid
