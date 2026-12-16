"""Data contracts shared between modules."""
import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NOT_FOUND = "I couldn't find this in the RBI circulars I have indexed."
Status = Literal["in_force", "not_yet_effective", "withdrawn"]
Mode = Literal["vector", "hybrid", "hybrid_rerank"]


class Contract(BaseModel):
    """Base model that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid")


class DocumentRecord(Contract):
    """One line of documents.jsonl."""

    doc_id: str
    title: str
    circular_no: str
    date: dt.date
    department: str
    url: str
    pdf_path: str
    num_pages: int = Field(ge=1)
    parser: str
    status: Status = "in_force"


class ChunkRecord(Contract):
    """One line of chunks.jsonl."""

    chunk_id: str
    doc_id: str
    title: str
    circular_no: str
    date: dt.date
    page: int = Field(ge=1)
    section: str
    url: str
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    status: Status = "in_force"


class RetrievalResult(Contract):
    """One ranked retrieval hit."""

    chunk: ChunkRecord
    score: float
    source: Literal["vector", "bm25", "rrf", "rerank"]
    rank: int = Field(ge=1)


class Source(Contract):
    """A cited source in an answer."""

    circular_no: str
    title: str
    page: int = Field(ge=1)
    snippet: str
    url: str
    score: float


class AnswerResponse(Contract):
    """Returned by answer() and the API."""

    question: str
    answer: str
    found: bool
    sources: list[Source]
    latency_ms: int = Field(ge=0)
    mode: Mode

    @model_validator(mode="after")
    def check_not_found(self) -> "AnswerResponse":
        """Enforce the fixed not-found shape."""
        if not self.found and (self.answer != NOT_FOUND or self.sources):
            raise ValueError("not-found needs the fixed answer and no sources")
        return self


class EvalQuestion(Contract):
    """One entry of dataset.json."""

    id: str
    type: Literal["factual", "multi_doc", "amendment", "unanswerable"]
    question: str
    expected_answer: str
    gold_doc_ids: list[str]
    gold_pages: list[int]
    answerable: bool
    split: Literal["dev", "holdout"]
    verified: bool = False

    @model_validator(mode="after")
    def check_gold(self) -> "EvalQuestion":
        """Keep type, answerability and gold labels consistent."""
        if self.answerable == (self.type == "unanswerable"):
            raise ValueError("answerable must be false only for unanswerable questions")
        if not self.answerable and (self.gold_doc_ids or self.gold_pages):
            raise ValueError("unanswerable questions have no gold labels")
        if self.answerable and not (self.gold_doc_ids and self.gold_pages):
            raise ValueError("answerable questions need gold labels")
        return self
