"""Expand request/response schemas for the full writing suite."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ParaphraseRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    mode: Literal["standard", "fluency", "formal", "simple", "creative", "academic", "expand", "shorten", "custom"] = "standard"
    custom_instruction: str = Field(default="", max_length=500)
    strength: int | None = Field(default=None, ge=0, le=100)
    seed: int = 7
    save: bool = True


class GrammarRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    save: bool = True


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    level: Literal["short", "medium", "long"] = "medium"
    save: bool = True


class WriterRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=400)
    tone: str = "natural"
    length: Literal["short", "medium", "long"] = "medium"
    seed: int = 7
    save: bool = True


class WriterRewriteRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    tone: str = "natural"
    save: bool = True


class CitationRequest(BaseModel):
    authors: str | list[str] = ""
    year: str = "n.d."
    title: str = ""
    source: str = ""
    doi_or_url: str = ""
    style: Literal["APA", "MLA", "CHICAGO", "IEEE", "VANCOUVER"] = "APA"
    number: int = 1
    save: bool = True


class PlagiarismSource(BaseModel):
    title: str = "Untitled source"
    text: str = Field(min_length=1, max_length=200_000)
    url: str = ""


class PlagiarismRequest(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    sources: list[PlagiarismSource] = Field(default_factory=list)
    include_history: bool = True
    save: bool = True


class WebSimilarityRequest(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    consent: Literal[True]


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    source: str = "en"
    target: str = "es"
    save: bool = True


class SettingsPatch(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)


class HistoryQuery(BaseModel):
    limit: int = Field(default=30, ge=1, le=200)
    offset: int = Field(default=0, ge=0)
    kind: str | None = None
    q: str | None = None
