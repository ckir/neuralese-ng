"""Method B: Zero-shot multi-slot Patchscopes residual-stream decoder."""

from __future__ import annotations

import time
from typing import Any

import torch

from neuralese.capture.latent_thought import greedy_decode_from_past
from neuralese.config import batch_to_device
from neuralese.protocol import NeuralesePacket
from neuralese.translators.base import BaseTranslator, TranslationResult

DEFAULT_PATCHSCOPES_PROMPT = (
    "Interpret the internal thought vectors below as one concise English sentence.\n"
    "Internal thought: _ _ _ _ _ _\n"
    "Plain English meaning:"
)


class PatchscopesTranslator(BaseTranslator):
    """Decodes neuralese vectors by patching them into a natural-language inspection prompt.

    This is Method B: a zero-shot translator that injects neuralese vectors
    into a prompt template at placeholder slots and decodes the result.

    Attributes:
        method_name: The translation method identifier ("patchscopes").
        target_layer: Transformer layer to patch into (default: 27).
        max_segments: Maximum number of vector segments to patch (default: 6).
        max_new_tokens: Maximum tokens to generate (default: 60).
    """

    method_name = "patchscopes"

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        target_layer: int = 27,
        prompt_template: str = DEFAULT_PATCHSCOPES_PROMPT,
        max_segments: int = 6,
        max_new_tokens: int = 60,
    ) -> None:
        """Initialize the Patchscopes translator.

        Args:
            model: The subject model for patching.
            tokenizer: Tokenizer for the subject model.
            target_layer: Transformer layer index for patching (default: 27).
            prompt_template: Prompt template with '_' placeholders (default: DEFAULT_PATCHSCOPES_PROMPT).
            max_segments: Maximum number of vector segments (default: 6).
            max_new_tokens: Maximum tokens to generate (default: 60).
        """
        self.model = model
        self.tokenizer = tokenizer
        self.target_layer = target_layer
        self.prompt_template = prompt_template
        self.max_segments = max_segments
        self.max_new_tokens = max_new_tokens
        self._cached_target_rms: float | None = None

    def _get_layers(self) -> Any:
        """Get the model's layer sequence.

        Returns:
            The model.layers attribute if available.

        Raises:
            AttributeError: If the model does not expose model.layers.
        """
        inner = getattr(self.model, "model", self.model)
        if hasattr(inner, "layers"):
            return inner.layers
        raise AttributeError("Model does not expose `model.layers` for Patchscopes hooking")

    def _find_placeholder_positions(self, input_ids: torch.Tensor) -> list[int]:
        """Find placeholder token positions in the encoded prompt.

        Args:
            input_ids: Token IDs of the encoded prompt.

        Returns:
            List of token positions containing '_' or '?' placeholders.
            Falls back to the second-to-last position if no placeholders found.
        """
        ids = input_ids[0].tolist()
        positions = [
            pos
            for pos, tid in enumerate(ids)
            if "_" in self.tokenizer.decode([tid], skip_special_tokens=False)
            or "?" in self.tokenizer.decode([tid], skip_special_tokens=False)
        ]
        if positions:
            return positions
        return [max(0, len(ids) - 2)]

    @torch.inference_mode()
    def _measure_target_rms(self, enc: dict[str, torch.Tensor], layer_idx: int, pos: int) -> float:
        """Measure RMS norm at the target position in the specified layer.

        Caches the result for subsequent calls.

        Args:
            enc: Tokenized input dictionary.
            layer_idx: Target layer index.
            pos: Position in the sequence to measure.

        Returns:
            RMS norm value at the target position.
        """
        if self._cached_target_rms is not None:
            return self._cached_target_rms

        layers = self._get_layers()
        captured: list[float] = []

        def measure_hook(_module: Any, _inp: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.shape[1] > pos:
                vec = hidden[:, pos, :].float()
                rms = float(torch.sqrt(torch.mean(vec * vec)).clamp_min(1e-6).item())
                captured.append(rms)

        handle = layers[layer_idx].register_forward_hook(measure_hook)
        try:
            self.model(**enc, use_cache=False)
        finally:
            handle.remove()

        self._cached_target_rms = captured[0] if captured else 1.0
        return self._cached_target_rms

    @torch.inference_mode()
    def _decode_patched_slots(
        self,
        slot_vectors: list[torch.Tensor],
        enc: dict[str, torch.Tensor],
        layer_idx: int,
        placeholder_positions: list[int],
        target_rms: float,
    ) -> str:
        """Decode patched neuralese vectors into natural language.

        Args:
            slot_vectors: List of neuralese vectors to patch.
            enc: Tokenized input dictionary.
            layer_idx: Target layer index for patching.
            placeholder_positions: Positions to patch vectors into.
            target_rms: Target RMS scaling factor.

        Returns:
            Decoded English string from the patched model.
        """
        layers = self._get_layers()
        scaled_slots: list[tuple[int, torch.Tensor]] = []
        for pos, vec in zip(placeholder_positions, slot_vectors, strict=False):
            v = vec.float()
            v_rms = float(torch.sqrt(torch.mean(v * v)).clamp_min(1e-6).item())
            scaled_slots.append((pos, v * (target_rms / v_rms)))

        def patch_hook(_module: Any, _inp: Any, output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            patched = hidden.clone()
            did_patch = False
            for pos, scaled_vec in scaled_slots:
                if patched.shape[1] > pos:
                    patched[:, pos, :] = scaled_vec.to(device=patched.device, dtype=patched.dtype)
                    did_patch = True
            if not did_patch:
                return output
            return (patched,) + output[1:] if isinstance(output, tuple) else patched

        handle = layers[layer_idx].register_forward_hook(patch_hook)
        try:
            outputs = self.model(**enc, use_cache=True)
        finally:
            handle.remove()

        return greedy_decode_from_past(
            model=self.model,
            tokenizer=self.tokenizer,
            last_logits=outputs.logits[:, -1, :],
            past_key_values=outputs.past_key_values,
            seq_len=int(enc["input_ids"].shape[1]),
            max_new_tokens=self.max_new_tokens,
        )

    @torch.inference_mode()
    def translate(self, packet: NeuralesePacket) -> TranslationResult:
        """Translate a NeuralesePacket using Patchscopes method.

        Args:
            packet: The NeuralesePacket to translate.

        Returns:
            TranslationResult with decoded text and latency metrics.
        """
        t0 = time.perf_counter()
        device = next(self.model.parameters()).device
        layers = self._get_layers()
        layer_idx = min(self.target_layer, len(layers) - 1)

        enc = batch_to_device(self.tokenizer(self.prompt_template, return_tensors="pt"), device)
        positions = self._find_placeholder_positions(enc["input_ids"])
        target_rms = self._measure_target_rms(enc, layer_idx, positions[0])

        vecs = packet.vectors.to(device=device)
        num_slots = min(len(positions), self.max_segments, vecs.shape[0])
        chunks = torch.chunk(vecs, chunks=num_slots, dim=0)
        slot_vectors = [chunk.mean(dim=0) for chunk in chunks]
        used_positions = positions[: len(slot_vectors)]

        reading = self._decode_patched_slots(
            slot_vectors=slot_vectors,
            enc=enc,
            layer_idx=layer_idx,
            placeholder_positions=used_positions,
            target_rms=target_rms,
        )
        step_probes = [
            {"slot": idx, "position": pos, "num_vectors": int(chunks[idx].shape[0])}
            for idx, pos in enumerate(used_positions)
        ]

        english = reading.strip() if reading.strip() else "(no coherent Patchscopes readout)"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TranslationResult(
            method=self.method_name,
            english=english,
            confidence=None,
            step_probes=step_probes,
            latency_ms=round(latency_ms, 2),
            metadata={"target_layer": layer_idx, "target_rms": round(target_rms, 4)},
        )
