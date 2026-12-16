"""FastAPI service: /health, /ask, /ask/stream, /sources/{doc_id}."""
import itertools
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from src.config import load_config
from src.generation.answer import LLMError, answer, answer_stream
from src.logging_setup import setup_logging
from src.retrieval.hybrid import retrieve

log = logging.getLogger("lexrag.api")
LLM_DOWN = "The language model service is unavailable. Please try again shortly."
SEARCH_DOWN = "The search service is unavailable. Please try again shortly."


class Filters(BaseModel):
    """Optional date range."""

    date_from: date | None = None
    date_to: date | None = None


class AskRequest(BaseModel):
    """Request body for /ask and /ask/stream."""

    question: str = Field(max_length=1000)
    filters: Filters | None = None
    mode: Literal["vector", "hybrid", "hybrid_rerank"] | None = None

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        """Reject empty questions."""
        if not value.strip():
            raise ValueError("question must not be empty")
        return value.strip()


class TTLCache:
    """Small in-memory cache with expiry."""

    def __init__(self, ttl: int, size: int = 1000) -> None:
        self.ttl, self.size, self.items = ttl, size, {}

    def get(self, key: str):
        """Return a live entry or None."""
        entry = self.items.get(key)
        if entry and time.monotonic() - entry[0] < self.ttl:
            return entry[1]
        self.items.pop(key, None)
        return None

    def set(self, key: str, value: dict) -> None:
        """Store an entry, dropping the oldest when full."""
        if len(self.items) >= self.size:
            self.items.pop(next(iter(self.items)))
        self.items[key] = (time.monotonic(), value)


def event(payload: dict) -> str:
    """Format one server-sent event."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(cfg: dict | None = None, warm: bool = True) -> FastAPI:
    """Build the app. Models and indexes load once at startup."""
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        conf = cfg or load_config()
        state["cfg"] = conf
        state["cache"] = TTLCache(conf["api"]["cache_ttl_seconds"])
        meta, chunks = Path(conf["paths"]["metadata_file"]), Path(conf["paths"]["chunks_file"])
        state["docs"] = ({d["doc_id"]: d for d in map(json.loads, meta.read_text(encoding="utf-8").splitlines())}
                         if meta.exists() else {})
        state["chunks"] = sum(1 for _ in chunks.open(encoding="utf-8")) if chunks.exists() else 0
        if warm:
            try:
                retrieve("warm up", conf)
            except Exception:
                log.exception("Warm-up failed; is the index built and Qdrant running?")
        yield

    app = FastAPI(title="LexRAG", lifespan=lifespan)
    origin = (cfg or {}).get("api", {}).get("cors_origin") or load_config()["api"]["cors_origin"]
    app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["GET", "POST"], allow_headers=["*"])

    def prepare(req: AskRequest):
        conf = state["cfg"]
        if req.mode:
            conf = {**conf, "retrieval": {**conf["retrieval"], "mode": req.mode}}
        filters = {k: v.isoformat() for k, v in (req.filters.model_dump() if req.filters else {}).items() if v}
        key = json.dumps([req.question, filters, conf["retrieval"]["mode"]])
        return conf, filters, key

    def search(req_conf: dict, question: str, filters: dict) -> list[dict]:
        try:
            return retrieve(question, req_conf, filters)
        except Exception:
            log.exception("Retrieval failed")
            raise HTTPException(503, SEARCH_DOWN)

    def record(question: str, final: dict, top: float | None) -> None:
        line = json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "question": question,
                           "found": final["found"], "top_score": top, "latency_ms": final["latency_ms"],
                           "mode": final["mode"]}, ensure_ascii=False)
        log.info(line)
        path = Path(state["cfg"]["paths"]["request_log"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    @app.get("/health")
    def health() -> dict:
        """Report status, indexed chunk count and retrieval mode."""
        return {"status": "ok", "chunks": state["chunks"], "mode": state["cfg"]["retrieval"]["mode"]}

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        """Return a complete cited answer."""
        conf, filters, key = prepare(req)
        if (cached := state["cache"].get(key)) is not None:
            return cached
        hits = search(conf, req.question, filters)
        try:
            final = answer(req.question, conf, filters, hits=hits)
        except LLMError:
            log.exception("LLM failure")
            raise HTTPException(503, LLM_DOWN)
        state["cache"].set(key, final)
        record(req.question, final, hits[0]["score"] if hits else None)
        return final

    @app.post("/ask/stream")
    def ask_stream(req: AskRequest) -> StreamingResponse:
        """Stream the answer as server-sent events."""
        conf, filters, key = prepare(req)
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

        def done(final: dict) -> str:
            return event({"done": True, "sources": final["sources"], "found": final["found"],
                          "latency_ms": final["latency_ms"], "answer": final["answer"]})

        if (cached := state["cache"].get(key)) is not None:
            body = itertools.chain([event({"delta": cached["answer"]})], [done(cached)])
            return StreamingResponse(body, media_type="text/event-stream", headers=headers)
        hits = search(conf, req.question, filters)
        stream = answer_stream(req.question, conf, filters, hits=hits)
        try:
            first = next(stream)
        except LLMError:
            log.exception("LLM failure")
            raise HTTPException(503, LLM_DOWN)

        def body():
            try:
                for item in itertools.chain([first], stream):
                    if isinstance(item, str):
                        yield event({"delta": item})
                    else:
                        state["cache"].set(key, item)
                        record(req.question, item, hits[0]["score"] if hits else None)
                        yield done(item)
            except LLMError:
                log.exception("LLM failure mid-stream")
                yield event({"error": LLM_DOWN})

        return StreamingResponse(body(), media_type="text/event-stream", headers=headers)

    @app.get("/sources/{doc_id}")
    def sources(doc_id: str) -> dict:
        """Return a document record."""
        if doc_id not in state["docs"]:
            raise HTTPException(404, "Document not found")
        return state["docs"][doc_id]

    return app


app = create_app()
