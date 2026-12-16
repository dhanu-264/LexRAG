
"""Non-streaming Groq LLM helper used by evaluation tools."""

from openai import OpenAI, OpenAIError

from src.config import load_secrets


def complete(
    system: str,
    prompt: str,
    cfg: dict,
    model: str | None = None,
    max_tokens: int = 600
) -> str:
    """Return the text of one Groq LLM reply."""

    g = cfg["generation"]

    if g["provider"] != "groq":
        raise ValueError(f"Unsupported provider: {g['provider']}")

    key = load_secrets(("GROQ_API_KEY",))["GROQ_API_KEY"]

    client = OpenAI(
        api_key=key,
        base_url="https://api.groq.com/openai/v1"
    )

    try:
        reply = client.chat.completions.create(
            model=model or g["model"],
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ]
        )

        return reply.choices[0].message.content or ""

    except OpenAIError as error:
        raise RuntimeError(
            f"Groq request failed: {type(error).__name__}: {error}"
        ) from error
