"""Neuralese wire protocol, tensor validation, and SafeTensors serialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field
from safetensors.torch import load_file, save_file

NeuraleseSpace = Literal["hidden_layer", "soft_embed"]
NeuraleseMode = Literal["latent_thought", "agent_handoff", "external"]


class NeuraleseMetadata(BaseModel):
    """Structured metadata describing a captured neuralese packet.

    Attributes:
        source_model: The model that generated the neuralese vectors (e.g., "Qwen/Qwen3-8B").
        mode: The capture mode - "latent_thought", "agent_handoff", or "external".
        space: The vector space type - "hidden_layer" or "soft_embed".
        layer_index: The transformer layer index for hidden_layer space.
        num_steps: Number of continuous thought steps captured.
        hidden_dim: Dimension of the hidden state vectors.
        sender_role: Role identifier of the sending agent (for agent handoffs).
        receiver_role: Role identifier of the receiving agent (for agent handoffs).
        surface_prompt: The original text prompt that initiated the capture.
        surface_output: The surface-level text output (for safety comparison).
        extra: Additional metadata fields for extensibility.
    """

    source_model: str
    mode: NeuraleseMode
    space: NeuraleseSpace
    layer_index: int | None = None
    num_steps: int = Field(..., ge=1)
    hidden_dim: int = Field(..., ge=1)
    sender_role: str | None = None
    receiver_role: str | None = None
    surface_prompt: str | None = None
    surface_output: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def _validate_tensor_2d(
    tensor: torch.Tensor, name: str, expected_dim: int | None = None
) -> torch.Tensor:
    """Validate that a tensor is a non-empty, 2D, finite floating-point tensor.

    Args:
        tensor: The tensor to validate.
        name: Human-readable name for error messages.
        expected_dim: Expected hidden dimension size (optional).

    Returns:
        The validated tensor.

    Raises:
        TypeError: If tensor is not a torch.Tensor.
        ValueError: If tensor shape, dtype, or values are invalid.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D [steps, dim], got shape {tuple(tensor.shape)}")
    if tensor.shape[0] < 1 or tensor.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}")
    if not torch.is_floating_point(tensor):
        raise ValueError(f"{name} must be a floating-point tensor, got {tensor.dtype}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf values")
    if expected_dim is not None and tensor.shape[1] != expected_dim:
        raise ValueError(
            f"{name} hidden dim {tensor.shape[1]} does not match metadata hidden_dim {expected_dim}"
        )
    return tensor


@dataclass
class NeuralesePacket:
    """Wire packet carrying raw neuralese vectors and provenance metadata.

    A NeuralesePacket represents captured latent vectors from a language model,
    consisting of:
    - vectors: [num_steps, hidden_dim] float tensor of continuous thought vectors
    - metadata: Pydantic model with provenance and provenance information
    - wire_embeds: Optional soft-embed vectors (RMS-normed token mixtures)

    Attributes:
        vectors: Main latent state tensor capturing continuous thought steps.
        metadata: Structured metadata describing the capture context.
        wire_embeds: Optional soft embedding vectors for mixed-space capture.

    Example:
        >>> packet = NeuralesePacket(vectors=tensor, metadata=meta)
        >>> save_packet(packet, "output/my_capture")
    """

    vectors: torch.Tensor
    metadata: NeuraleseMetadata
    wire_embeds: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Validate packet integrity after initialization.

        Raises:
            ValueError: If vectors or wire_embeds fail validation.
        """
        _validate_tensor_2d(self.vectors, "vectors", self.metadata.hidden_dim)
        if self.vectors.shape[0] != self.metadata.num_steps:
            raise ValueError(
                f"vectors step count {self.vectors.shape[0]} != metadata.num_steps {self.metadata.num_steps}"
            )
        if self.wire_embeds is not None:
            _validate_tensor_2d(self.wire_embeds, "wire_embeds", self.metadata.hidden_dim)

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> NeuralesePacket:
        """Return a copy of the packet moved to the specified device and optional dtype.

        Args:
            device: Target device (e.g., "cuda:0", "cpu") or torch.device object.
            dtype: Target dtype (e.g., torch.bfloat16). If None, preserves current dtype.

        Returns:
            A new NeuralesePacket on the specified device and dtype.
        """
        vecs = self.vectors.to(device=device, dtype=dtype or self.vectors.dtype)
        wire = (
            self.wire_embeds.to(device=device, dtype=dtype or self.wire_embeds.dtype)
            if self.wire_embeds is not None
            else None
        )
        return NeuralesePacket(
            vectors=vecs, metadata=self.metadata.model_copy(deep=True), wire_embeds=wire
        )


def _resolve_packet_paths(path_prefix: str | Path) -> tuple[Path, Path]:
    """Resolve `.safetensors` and `.json` paths from a prefix or file path.

    Args:
        path_prefix: A path prefix, `.safetensors` path, or `.json` path.

    Returns:
        Tuple of (safetensors_path, json_path).

    Example:
        >>> st_path, json_path = _resolve_packet_paths("output/capture")
        >>> st_path == Path("output/capture.safetensors")
        True
    """
    p = Path(path_prefix)
    if p.suffix == ".safetensors":
        st_path = p
        json_path = p.with_suffix(".json")
    elif p.suffix == ".json":
        json_path = p
        st_path = p.with_suffix(".safetensors")
    else:
        st_path = p.parent / f"{p.name}.safetensors"
        json_path = p.parent / f"{p.name}.json"
    return st_path, json_path


def save_packet(packet: NeuralesePacket, path_prefix: str | Path) -> tuple[Path, Path]:
    """Save a NeuralesePacket to `<prefix>.safetensors` and `<prefix>.json`.

    Args:
        packet: The NeuralesePacket to save.
        path_prefix: Output path prefix (will add .safetensors and .json extensions).

    Returns:
        Tuple of (safetensors_path, json_path) for the saved files.

    Example:
        >>> packet = create_packet(prompt)
        >>> save_packet(packet, "output/my_capture")
    """
    st_path, json_path = _resolve_packet_paths(path_prefix)
    st_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {
        "vectors": packet.vectors.detach().cpu().contiguous(),
    }
    if packet.wire_embeds is not None:
        tensors["wire_embeds"] = packet.wire_embeds.detach().cpu().contiguous()

    save_file(tensors, str(st_path))
    json_path.write_text(packet.metadata.model_dump_json(indent=2), encoding="utf-8")
    return st_path, json_path


def load_packet(path_prefix: str | Path, device: str = "cpu") -> NeuralesePacket:
    """Load a NeuralesePacket from `<prefix>.safetensors` and `<prefix>.json`.

    Args:
        path_prefix: Path prefix, `.safetensors` path, or `.json` path.
        device: Device to load tensors onto (default: "cpu").

    Returns:
        The loaded NeuralesePacket.

    Raises:
        FileNotFoundError: If either the .safetensors or .json file is missing.

    Example:
        >>> packet = load_packet("output/my_capture.safetensors")
        >>> print(packet.metadata.source_model)
        'Qwen/Qwen3-8B'
    """
    st_path, json_path = _resolve_packet_paths(path_prefix)
    if not st_path.exists():
        raise FileNotFoundError(f"Tensor packet not found: {st_path}")
    if not json_path.exists():
        raise FileNotFoundError(f"Metadata JSON not found: {json_path}")

    tensors = load_file(str(st_path), device=device)
    metadata = NeuraleseMetadata.model_validate_json(json_path.read_text(encoding="utf-8"))
    return NeuralesePacket(
        vectors=tensors["vectors"],
        wire_embeds=tensors.get("wire_embeds"),
        metadata=metadata,
    )
