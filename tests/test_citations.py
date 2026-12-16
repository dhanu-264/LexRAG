from src.generation import answer as module
from src.generation.citations import strip_invalid
from src.schemas import NOT_FOUND
from tests.conftest import make_chunk


def test_invented_citation_stripped():
    text, valid = strip_invalid("A [RBI/2025-26/1, p.1]. B [RBI/9999-00/9, p.3].", [make_chunk(1, "x")])
    assert "9999" not in text and valid == [("RBI/2025-26/1", 1)]


def test_cited_answer(cfg, monkeypatch):
    monkeypatch.setattr(module, "_llm_stream", lambda p, c: iter(["Limit set [RBI/2025-26/4, p.1]."]))
    result = module.answer("gold loan limit", cfg)
    assert result["found"] and result["sources"][0]["page"] == 1


def test_uncited_answer_refused(cfg, monkeypatch):
    monkeypatch.setattr(module, "_llm_stream", lambda p, c: iter(["The limit is 75%."]))
    assert module.answer("gold loan", cfg)["answer"] == NOT_FOUND


def test_off_topic_skips_llm(cfg, monkeypatch):
    monkeypatch.setattr(module, "_llm_stream", lambda p, c: (_ for _ in ()).throw(AssertionError))
    assert module.answer("weather tomorrow", cfg)["answer"] == NOT_FOUND
