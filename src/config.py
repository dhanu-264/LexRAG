"""Single loader for config.yaml settings and .env secrets."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

REQUIRED: dict[str, tuple[str, ...]] = {
    "paths": ("raw_dir", "processed_dir", "chunks_file", "metadata_file", "bm25_file",
              "request_log", "experiments_file"),
    "scraper": ("base_url", "listing_path", "user_agent", "delay_seconds", "max_documents"),
    "parsing": ("parser",),
    "chunking": ("min_tokens", "max_tokens", "overlap_tokens"),
    "embedding": ("model", "batch_size", "normalize"),
    "vector_store": ("url", "collection"),
    "retrieval": ("mode", "vector_top_k", "bm25_top_k", "rrf_k", "rerank_model",
                  "rerank_top_k", "min_rerank_score"),
    "generation": ("provider", "model", "max_tokens", "thinking", "effort"),
    "api": ("host", "port", "cache_ttl_seconds", "cors_origin"),
}


class ConfigError(Exception):
    """Raised when a setting or secret is missing or invalid."""


def load_config(path: str | Path = "config.yaml") -> dict:
    """Load and validate the YAML config."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    missing = [f"{section}.{key}" for section, keys in REQUIRED.items()
               for key in keys if key not in (cfg.get(section) or {})]
    if missing:
        raise ConfigError(f"Missing config keys: {', '.join(missing)}")
    if os.getenv("QDRANT_URL"):
        cfg["vector_store"]["url"] = os.environ["QDRANT_URL"]
    if cfg["retrieval"]["mode"] not in ("vector", "hybrid", "hybrid_rerank"):
        raise ConfigError("retrieval.mode must be vector, hybrid or hybrid_rerank")
    return cfg


def load_secrets(required: tuple[str, ...] = (), env_file: str | Path = ".env") -> dict[str, str]:
    """Load .env and fail clearly if a required secret is empty."""
    load_dotenv(env_file)
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ConfigError(f"Missing secrets (set them in .env): {', '.join(missing)}")
    names = ("GROQ_API_KEY", "QDRANT_API_KEY", "HF_TOKEN", "LOG_LEVEL")
    return {name: os.getenv(name, "") for name in names}
