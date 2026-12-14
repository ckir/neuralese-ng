"""Dataset generation and cross-model NeuraleseProjector + LoRA training.

This module provides training infrastructure:
- ScenarioSpec: Definition of a scenario before neuralese capture
- DatasetRecord: Captured dataset record with tensor references
- generate_dataset: Creates topic-disjoint train/val/test splits
- TrainConfig: Hyperparameters for model training
- train_projector: Two-stage Tuned-Lens + frozen-decoder training

Training is Stage 1 (Tuned-Lens alignment) then Stage 2 (residual fine-tuning).
"""

from neuralese.training.dataset import DatasetRecord, ScenarioSpec, generate_dataset
from neuralese.training.train_projector import TrainConfig, train_projector

__all__ = ["DatasetRecord", "ScenarioSpec", "TrainConfig", "generate_dataset", "train_projector"]
