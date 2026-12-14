"""Neuralese-to-English translator implementations."""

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
