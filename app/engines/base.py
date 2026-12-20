"""Engine contracts shared by the demo and neural implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.schemas import HumanizeOptions

ProgressFn = Callable[[dict[str, Any]], None]


class ModelNotReady(RuntimeError):
    """Raised when a neural engine is requested but its weights/runtime are absent."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


@dataclass
class Detection:
    overall: float
    spans: list[dict] = field(default_factory=list)
    sentences: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    engine: str = "mock"
    elapsed_ms: int = 0

    @property
    def verdict(self) -> str:
        if self.overall >= 0.7:
            return "Likely AI-generated"
        if self.overall >= 0.4:
            return "Mixed signals"
        return "Likely human-written"


class HumanizerEngine(ABC):
    name = "base"

    @abstractmethod
    def humanize(
        self,
        text: str,
        options: HumanizeOptions,
        *,
        feedback: list[dict] | None = None,
        round_index: int = 1,
        progress: ProgressFn | None = None,
    ) -> str: ...


class DetectorEngine(ABC):
    name = "base"

    @abstractmethod
    def detect(self, text: str, sensitivity: float = 0.5) -> Detection: ...
