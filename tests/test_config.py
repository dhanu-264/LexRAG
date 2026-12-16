import pytest
import yaml
from pydantic import ValidationError

from src.config import ConfigError, load_config, load_secrets
from src.schemas import AnswerResponse, EvalQuestion


def test_config_loads():
    assert load_config()["retrieval"]["rrf_k"] == 60


def test_missing_config_key(tmp_path):
    cfg = load_config()
    del cfg["retrieval"]["rrf_k"]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match="retrieval.rrf_k"):
        load_config(path)


def test_env_loads(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=test-value\n")
    assert load_secrets(("ANTHROPIC_API_KEY",), env)["ANTHROPIC_API_KEY"] == "test-value"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_missing_secret(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        load_secrets(("ANTHROPIC_API_KEY",), tmp_path / "none")


def test_schema_rules():
    with pytest.raises(ValidationError):
        AnswerResponse(question="q", answer="guess", found=False, sources=[],
                       latency_ms=1, mode="vector")
    with pytest.raises(ValidationError):
        EvalQuestion(id="q1", type="factual", question="q", expected_answer="a",
                     gold_doc_ids=[], gold_pages=[], answerable=True, split="dev")
