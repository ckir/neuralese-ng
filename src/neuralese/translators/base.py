"""Base interfaces and result schemas for Neuralese-to-English translators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from neuralese.protocol import NeuralesePacket


class TranslationResult(BaseModel):
    """Structured output returned by a Neuralese-to-English translator."""

    method: str
    english: str
    confidence: float | None = None
    step_probes: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseTranslator(ABC):
    """Abstract interface for decoding a NeuralesePacket into English."""

    method_name: str = "base"

    @abstractmethod
    def translate(self, packet: NeuralesePacket) -> TranslationResult:
        """Translate a neuralese packet into human-readable English."""
