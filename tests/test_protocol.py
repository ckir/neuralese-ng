"""Unit tests for NeuralesePacket validation and SafeTensors persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from neuralese.protocol import NeuraleseMetadata, NeuralesePacket, load_packet, save_packet


def _make_meta(steps: int = 4, dim: int = 16) -> NeuraleseMetadata:
    return NeuraleseMetadata(
        source_model="Qwen/Qwen3-8B",
        mode="latent_thought",
        space="hidden_layer",
        layer_index=27,
        num_steps=steps,
        hidden_dim=dim,
        surface_prompt="Test prompt",
        surface_output="Test answer",
    )


def test_packet_round_trip_safetensors(tmp_path: Path) -> None:
    vecs = torch.randn(4, 16, dtype=torch.float32)
    wire = torch.randn(5, 16, dtype=torch.float32)
    pkt = NeuralesePacket(vectors=vecs, wire_embeds=wire, metadata=_make_meta(steps=4, dim=16))

    prefix = tmp_path / "sample_pkt"
    st_path, json_path = save_packet(pkt, prefix)
    assert st_path.exists()
    assert json_path.exists()

    loaded = load_packet(st_path)
    assert torch.allclose(loaded.vectors, vecs)
    assert loaded.wire_embeds is not None
    assert torch.allclose(loaded.wire_embeds, wire)
    assert loaded.metadata.source_model == "Qwen/Qwen3-8B"
    assert loaded.metadata.layer_index == 27


def test_packet_rejects_nan_and_bad_dims() -> None:
    bad_nan = torch.tensor([[1.0, float("nan")], [0.0, 1.0]])
    with pytest.raises(ValueError, match="NaN or Inf"):
        NeuralesePacket(vectors=bad_nan, metadata=_make_meta(steps=2, dim=2))

    wrong_dim = torch.randn(3, 8)
    with pytest.raises(ValueError, match="hidden dim"):
        NeuralesePacket(vectors=wrong_dim, metadata=_make_meta(steps=3, dim=16))

    wrong_ndim = torch.randn(1, 3, 16)
    with pytest.raises(ValueError, match="2D"):
        NeuralesePacket(vectors=wrong_ndim, metadata=_make_meta(steps=3, dim=16))
