"""Neuralese-to-English translator and AI safety oversight toolkit.

This package provides:
- NeuralesePacket: Wire protocol for capturing model latent states
- NeuralesePipeline: Unified interface for capture, translation, and oversight
- Translators: Methods to decode neuralese (LogitLens, Patchscopes, Projector)
- Oversight: AI safety auditing aligned with Microsoft's Dec 8, 2026 taxonomy
"""

from neuralese.config import ModelConfig, ProjectorConfig, RemoteConfig

__all__ = ["ModelConfig", "ProjectorConfig", "RemoteConfig"]
__version__ = "0.1.0"
