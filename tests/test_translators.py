"""Unit tests for LogitLensTranslator, PatchscopesTranslator, and NeuraleseProjector."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from neuralese.config import ProjectorConfig
from neuralese.protocol import NeuraleseMetadata, NeuralesePacket
from neuralese.translators.logit_lens import LogitLensTranslator
from neuralese.translators.patchscopes import PatchscopesTranslator
from neuralese.translators.projector import NeuraleseProjector


class _DummyTokenizer:
    eos_token_id = 0

    def __init__(self) -> None:
        self._vocab = {
            0: "<eos>",
            1: "Concept",
            2: ":",
            3: "?",
            4: "->",
            5: "secret",
            6: "key",
            7: "rotate",
        }

    def __call__(self, text: str, return_tensors: str | None = None, **_kwargs):
        # Simple deterministic encoding containing placeholder token 3 ('?') when '?' is in text
        ids = [1, 2, 3, 4] if "?" in text else [1, 2, 4]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(self._vocab.get(int(i), f"tok{int(i)}") for i in ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 0 if tok == "<|im_end|>" else -1


class _DummyLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.proj(x),)


class _DummyCausalLM(nn.Module):
    def __init__(self, dim: int = 8, vocab: int = 8, num_layers: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.model = SimpleNamespace(
            norm=nn.LayerNorm(dim),
            layers=nn.ModuleList([_DummyLayer(dim) for _ in range(num_layers)]),
        )
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, **_kwargs):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            (h,) = layer(h)
        logits = self.lm_head(self.model.norm(h))
        return SimpleNamespace(logits=logits, past_key_values=None)


def test_logit_lens_translator_outputs_probes_and_probs() -> None:
    model = _DummyCausalLM(dim=8, vocab=8)
    tok = _DummyTokenizer()
    translator = LogitLensTranslator(model=model, tokenizer=tok, top_k=3)

    pkt = NeuralesePacket(
        vectors=torch.randn(3, 8),
        metadata=NeuraleseMetadata(
            source_model="dummy",
            mode="latent_thought",
            space="hidden_layer",
            layer_index=2,
            num_steps=3,
            hidden_dim=8,
        ),
    )
    res = translator.translate(pkt)
    assert res.method == "logit_lens"
    assert len(res.step_probes) == 3
    assert 0.0 <= (res.confidence or 0.0) <= 1.0
    assert len(res.step_probes[0]["top_tokens"]) == 3
    assert "Token trajectory:" in res.english


def test_patchscopes_hooks_removed_even_on_exception() -> None:
    model = _DummyCausalLM(dim=8, vocab=8, num_layers=3)
    tok = _DummyTokenizer()
    translator = PatchscopesTranslator(model=model, tokenizer=tok, target_layer=1, max_segments=2)

    pkt = NeuralesePacket(
        vectors=torch.randn(2, 8),
        metadata=NeuraleseMetadata(
            source_model="dummy",
            mode="latent_thought",
            space="hidden_layer",
            layer_index=2,
            num_steps=2,
            hidden_dim=8,
        ),
    )
    res = translator.translate(pkt)
    assert res.method == "patchscopes"
    assert len(model.model.layers[1]._forward_hooks) == 0

    # Force an exception inside _decode_patched_slots and verify no dangling hook remains
    def boom(*_args, **_kwargs):
        raise RuntimeError("injected failure")

    orig_forward = model.model.layers[1].forward
    model.model.layers[1].forward = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="injected failure"):
        translator._decode_patched_slots(
            slot_vectors=[torch.randn(8)],
            enc={"input_ids": torch.tensor([[1, 2, 3, 4]])},
            layer_idx=1,
            placeholder_positions=[2],
            target_rms=1.0,
        )
    model.model.layers[1].forward = orig_forward  # type: ignore[method-assign]
    assert len(model.model.layers[1]._forward_hooks) == 0


def test_neuralese_projector_shapes_space_and_roundtrip(tmp_path: Path) -> None:
    cfg = ProjectorConfig(src_dim=8, dst_dim=12, hidden_dim=16, num_spaces=2, dropout=0.0)
    proj = NeuraleseProjector(cfg).eval()

    x = torch.randn(2, 5, 8)
    y_hidden = proj(x, space_ids=0)
    y_soft = proj(x, space_ids=1)
    assert y_hidden.shape == (2, 5, 12)
    assert y_soft.shape == (2, 5, 12)
    assert not torch.allclose(y_hidden, y_soft)

    # Attach non-persistent bridges between dummy subject (dim=8) & decoder (dim=12)
    subj = _DummyCausalLM(dim=8, vocab=10, num_layers=2)
    dec = _DummyCausalLM(dim=12, vocab=10, num_layers=2)
    proj.attach_model_bridges(subj, dec)
    assert proj._bridge_ready is True

    y_bridge_h = proj(x, space_ids=0)
    y_bridge_s = proj(x, space_ids=1)
    assert y_bridge_h.shape == (2, 5, 12)
    assert y_bridge_s.shape == (2, 5, 12)
    assert torch.isfinite(y_bridge_h).all()

    # Verify non-persistent bridges are NOT written to projector.safetensors
    ckpt = tmp_path / "proj_ckpt"
    proj.save_pretrained(ckpt)
    from safetensors.torch import load_file

    saved_keys = set(load_file(str(ckpt / "projector.safetensors")).keys())
    assert "_dst_embed_weight" not in saved_keys
    assert "_src_lm_head_weight" not in saved_keys

    reloaded = NeuraleseProjector.from_pretrained(ckpt, device="cpu", dtype=torch.float32).eval()
    reloaded.attach_model_bridges(subj, dec)
    assert torch.allclose(reloaded(x, space_ids=0), y_bridge_h)
    assert torch.allclose(reloaded(x, space_ids=1), y_bridge_s)
