"""Configuration models and helpers for Neuralese-to-English translation."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

import torch
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseSettings):
    """Model and hardware placement settings."""

    model_config = SettingsConfigDict(env_prefix="NEURALESE_", extra="ignore")

    subject_model: str = "Qwen/Qwen3-8B"
    translator_model: str = "Qwen/Qwen3-14B"
    subject_device: str = "cuda:0"
    translator_device: str = "cuda:1"
    capture_layer: int = 27
    patchscopes_target_layer: int = 27
    dtype: str = "bfloat16"


class RemoteConfig(BaseSettings):
    """Remote vast.ai GPU box SSH/rsync configuration."""

    model_config = SettingsConfigDict(env_prefix="NEURALESE_REMOTE_", extra="ignore")

    host: str = "69.67.154.148"
    port: int = 27424
    user: str = "root"
    ssh_key: str = "~/.ssh/neuralese_vast_ed25519"
    remote_dir: str = "/workspace/neuralese-ng"
    remote_venv: str = "/venv/main"


class ProjectorConfig(BaseSettings):
    """Cross-model continuous neuralese projector architecture settings."""

    model_config = SettingsConfigDict(env_prefix="NEURALESE_PROJECTOR_", extra="ignore")

    src_dim: int = 4096
    dst_dim: int = 5120
    hidden_dim: int = 1024
    num_spaces: int = 2  # 0 = hidden_layer, 1 = soft_embed
    dropout: float = 0.15
    default_init_scale: float = 0.03


SPACE_TO_ID: dict[str, int] = {
    "hidden_layer": 0,
    "soft_embed": 1,
}
ID_TO_SPACE: dict[int, str] = {v: k for k, v in SPACE_TO_ID.items()}


def resolve_torch_dtype(name: str) -> torch.dtype:
    """Resolve a string dtype name into a torch.dtype."""
    normalized = name.strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(mapping)}")
    return mapping[normalized]


def from_pretrained_kwargs(loader_fn: Any, dtype: torch.dtype, **extra: Any) -> dict[str, Any]:
    """Build compatible kwargs for transformers `from_pretrained` across versions."""
    kwargs: dict[str, Any] = dict(extra)
    params: Mapping[str, inspect.Parameter]
    try:
        sig = inspect.signature(loader_fn)
        params = sig.parameters
    except (TypeError, ValueError):
        params = {}

    if "dtype" in params:
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype
    return kwargs


def apply_chat_template_no_think(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    """Apply chat template with Qwen3 thinking tags disabled when supported."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        sig = inspect.signature(tokenizer.apply_chat_template)
        if "enable_thinking" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            kwargs["enable_thinking"] = False
    except (TypeError, ValueError):
        pass

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def batch_to_device(enc: Any, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Move a BatchEncoding or dict of tensors to `device` safely."""
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
