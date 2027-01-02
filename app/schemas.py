"""Pydantic request/response contracts shared by the API and the engines."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Tone = Literal["natural", "casual", "professional", "academic", "storytelling", "journalistic"]
Readability = Literal["keep", "simple", "balanced", "formal"]


class Span(BaseModel):
    start: int
    end: int
    score: float = Field(ge=0, le=1)
    label: str = "ai"
    text: str = ""


class SentenceScore(BaseModel):
    start: int
    end: int
    score: float = Field(ge=0, le=1)
    text: str = ""


class DetectionResult(BaseModel):
    overall: float = Field(ge=0, le=1)
    verdict: str
    spans: list[Span] = Field(default_factory=list)
    sentences: list[SentenceScore] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)
    engine: str = "mock"
    elapsed_ms: int = 0


class HumanizeOptions(BaseModel):
    tone: Tone = "natural"
    strength: int = Field(default=60, ge=0, le=100)
    readability: Readability = "keep"
    preserve_entities: bool = True
    keep_structure: bool = True
    temperature: float = Field(default=0.75, ge=0, le=2)
    top_p: float = Field(default=0.92, gt=0, le=1)
    repetition_penalty: float = Field(default=1.08, ge=0.8, le=1.5)
    max_new_tokens: int = Field(default=0, ge=0)  # 0 = auto
    passes: int = Field(default=1, ge=1, le=3)  # T5/BART re-runs on their own output
    seed: int = 7


class DetectRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    sensitivity: float = Field(default=0.5, ge=0, le=1)
    granularity: Literal["sentence", "paragraph"] = "sentence"


class HumanizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    options: HumanizeOptions = Field(default_factory=HumanizeOptions)
    model: Literal[
        "auto", "rnn", "stack", "style-stack", "flan-t5-base-style",
        "flan-t5-base-focus", "flan-t5-base-gan", "flan-t5-base-remote",
        "flan-t5-base-cc", "flan-t5-base-ft", "flan-t5-base",
        "textsight-t5-base", "t5", "bart", "open4b", "12b", "configured", "bonsai",
    ] = "auto"
    save: bool = True


class GanRequest(HumanizeRequest):
    max_rounds: int = Field(default=3, ge=1, le=8)
    detector_target: float = Field(default=0.12, ge=0, le=1)
    meaning_floor: float = Field(default=0.72, ge=0, le=1)
    patience: int = Field(default=1, ge=0, le=4)


class GanRound(BaseModel):
    index: int
    detector: float
    meaning: float
    reward: float
    accepted: bool
    reason: str
    spans: list[Span] = Field(default_factory=list)
    preview: str = ""
    elapsed_ms: int = 0
    text: str = ""


class MeaningReport(BaseModel):
    score: float
    similarity: float
    entity_recall: float
    length_ratio: float
    missing_entities: list[str] = Field(default_factory=list)


class GanResponse(BaseModel):
    input: str
    output: str
    before: DetectionResult
    after: DetectionResult
    meaning: MeaningReport
    rounds: list[GanRound] = Field(default_factory=list)
    accepted_rounds: int = 0
    converged: bool = False
    engine: str = "mock"
    elapsed_ms: int = 0
    options: GanRequest


class HistoryItem(BaseModel):
    id: int
    kind: str
    created_at: str
    title: str
    input_preview: str
    output_preview: str
    meta: dict[str, Any] = Field(default_factory=dict)


class HistoryDetail(HistoryItem):
    input_text: str
    output_text: str


class ModelInfo(BaseModel):
    key: str
    name: str
    role: str
    repo: str
    params_b: float | None = None
    quantization: str | None = None
    size_gb: float | None = None
    license: str | None = None
    downloaded: bool = False
    loaded: bool = False
    backend: str | None = None
    notes: str | None = None


class EngineStatus(BaseModel):
    mode: Literal["mock", "real", "hybrid"]
    humanizer: str
    detector: str
    torch_available: bool
    cuda_available: bool
    gpu_count: int
    gpus: list[dict[str, Any]] = Field(default_factory=list)
    message: str = ""
