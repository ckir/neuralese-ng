"""Neuralese capture engines for continuous thought and agent-to-agent handoffs.

This module provides the capture-side components:
- LatentThoughtEngine: Captures continuous thought vectors from a model
- AgentHandoffEngine: Enables agent-to-agent communication via neuralese
"""

from neuralese.capture.agent_handoff import AgentHandoffEngine
from neuralese.capture.latent_thought import LatentThoughtEngine

__all__ = ["AgentHandoffEngine", "LatentThoughtEngine"]
