"""Dataset generation and cross-model NeuraleseProjector + LoRA training."""

from neuralese.training.dataset import DatasetRecord, ScenarioSpec, generate_dataset
from neuralese.training.train_projector import TrainConfig, train_projector

__all__ = ["DatasetRecord", "ScenarioSpec", "TrainConfig", "generate_dataset", "train_projector"]
