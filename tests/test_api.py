import json

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.generation import answer as answer_module


@pytest.fixture
def client(cfg, tmp_path, monkeypatch):
    docs, chunks = tmp_path / "documents.jsonl", tmp_path / "chunks.jsonl"
    docs.write_text(json.dumps({"doc_id": "D1", "title": "T"}) + "\n")
    chunks.write_text("{}\n{}\n")
    cfg["paths"] |= {"metadata_file": str(docs), "chunks_file": str(chunks),
                     "request_log": str(tmp_path / "requests.jsonl")}
    cfg["retrieval"]["mode"] = "hybrid_rerank"
    calls = []

    def fake_llm(prompt, conf):
        calls.append(1)
        return iter(["Limit set ", "[RBI/2025-26/4, p.1]."])

    monkeypatch.setattr(answer_module, "_llm_stream", fake_llm)
    with TestClient(create_app(cfg, warm=False)) as test_client:
        test_client.calls, test_client.log = calls, tmp_path / "requests.jsonl"
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "chunks": 2, "mode": "hybrid_rerank"}


def test_ask_shape_cache_and_log(client):
    body = {"question": "gold loan limit"}
    first, second = client.post("/ask", json=body).json(), client.post("/ask", json=body).json()
    assert first["found"] and first["sources"][0]["page"] == 1 and first == second
    assert len(client.calls) == 1
    assert json.loads(client.log.read_text().splitlines()[0])["found"] is True


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_bad_questions_rejected(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_stream_events(client):
    text = client.post("/ask/stream", json={"question": "gold loan limit"}).text
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
    assert [e["delta"] for e in events[:-1]] == ["Limit set ", "[RBI/2025-26/4, p.1]."]
    assert events[-1]["done"] and events[-1]["found"] and events[-1]["sources"]


def test_off_topic_not_found(client):
    result = client.post("/ask", json={"question": "weather tomorrow"}).json()
    assert result["found"] is False and result["sources"] == [] and not client.calls


def test_llm_failure_is_503_without_trace(client, monkeypatch):
    def boom(prompt, conf):
        raise answer_module.LLMError("secret detail")
        yield

    monkeypatch.setattr(answer_module, "_llm_stream", boom)
    for path in ("/ask", "/ask/stream"):
        response = client.post(path, json={"question": "gold loan limit"})
        assert response.status_code == 503 and "secret" not in response.text and "Traceback" not in response.text


def test_sources(client):
    assert client.get("/sources/D1").json()["title"] == "T"
    assert client.get("/sources/nope").status_code == 404
