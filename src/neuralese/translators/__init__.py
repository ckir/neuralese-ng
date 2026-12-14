"""Neuralese-to-English translator implementations.

This module provides three translation methods:
- LogitLensTranslator: Zero-shot projection through unembedding head
- PatchscopesTranslator: Zero-shot residual-stream patching
- ProjectorTranslator: Trained Tuned-Lens Barycentric + frozen-decoder

All translators implement the BaseTranslator interface and return
TranslationResult objects with English output and metadata.
"""

from neuralese.translators.base import BaseTranslator, TranslationResult
from neuralese.translators.logit_lens import LogitLensTranslator
from neuralese.translators.patchscopes import PatchscopesTranslator
from neuralese.translators.projector import (
    NeuraleseProjector,
    ProjectorTranslator,
    build_translator_prompt_parts,
)

__all__ = [
    "BaseTranslator",
    "TranslationResult",
    "LogitLensTranslator",
    "PatchscopesTranslator",
    "NeuraleseProjector",
    "ProjectorTranslator",
    "build_translator_prompt_parts",
]
