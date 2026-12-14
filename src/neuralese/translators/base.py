"""Base interfaces and result schemas for Neuralese-to-English translators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from neuralese.protocol import NeuralesePacket


class TranslationResult(BaseModel):
    """Structured output returned by a Neuralese-to-English translator.

    Attributes:
        method: The translation method name (e.g., "logit_lens", "patchscopes", "trained_projector").
        english: The decoded English translation string.
        confidence: Optional confidence score (0-1) for the translation.
        step_probes: Per-step probe data for debugging and analysis.
        latency_ms: Translation latency in milliseconds.
        metadata: Additional method-specific metadata.
    """

    method: str
    english: str
    confidence: float | None = None
    step_probes: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseTranslator(ABC):
    """Abstract interface for decoding a NeuralesePacket into English.

    Subclasses must implement the translate() method to provide a concrete
    translation strategy.

    Attributes:
        method_name: Human-readable name for the translation method.
    """

    method_name: str = "base"

    @abstractmethod
    def translate(self, packet: NeuralesePacket) -> TranslationResult:
        """Translate a neuralese packet into human-readable English.

        Args:
            packet: The NeuralesePacket to translate.

        Returns:
            TranslationResult containing the decoded English and metadata.
        """
