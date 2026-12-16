"""Standard logging setup."""
import logging
import os


def setup_logging(level: str | None = None) -> None:
    """Configure root logging from the argument or LOG_LEVEL."""
    logging.basicConfig(
        level=(level or os.getenv("LOG_LEVEL") or "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
