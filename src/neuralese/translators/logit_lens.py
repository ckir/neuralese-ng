"""Method A: Zero-shot Logit Lens unembedding probe translator."""

from __future__ import annotations

import time
from typing import Any

import torch

from neuralese.protocol import NeuralesePacket
from neuralese.translators.base import BaseTranslator, TranslationResult


class LogitLensTranslator(BaseTranslator):
    """Projects neuralese vectors through final RMSNorm + LM unembedding head.

    This is Method A: a zero-shot translator that uses logit lens to decode
    latent states back into token probabilities.

    Attributes:
        method_name: The translation method identifier ("logit_lens").
        top_k: Number of top tokens to keep for each step (default: 5).
    """

    method_name = "logit_lens"

    def __init__(self, model: Any, tokenizer: Any, top_k: int = 5) -> None:
        """Initialize the Logit Lens translator.

        Args:
            model: The subject model (e.g., Qwen/Qwen3-8B) with unembedding head.
            tokenizer: Tokenizer for the subject model.
            top_k: Number of top tokens to keep for trajectory display (default: 5).
        """
        self.model = model
        self.tokenizer = tokenizer
        self.top_k = top_k

    def _get_final_norm(self) -> Any | None:
        """Get the final RMSNorm layer from the model.

        Returns:
            The norm layer if found, None otherwise.
        """
        inner = getattr(self.model, "model", self.model)
        return getattr(inner, "norm", None)

    def _get_lm_head(self) -> Any:
        """Get the language model unembedding head.

        Returns:
            The LM head (lm_head or get_output_embeddings()).

        Raises:
            AttributeError: If the model exposes neither lm_head nor get_output_embeddings.
        """
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head
        if hasattr(self.model, "get_output_embeddings"):
            head = self.model.get_output_embeddings()
            if head is not None:
                return head
        raise AttributeError(
            "Subject model exposes neither `lm_head` nor `get_output_embeddings()`"
        )

    @torch.inference_mode()
    def translate(self, packet: NeuralesePacket) -> TranslationResult:
        """Translate a NeuralesePacket using Logit Lens projection.

        Projects the hidden states through the final norm and unembedding head
        to obtain token probabilities, then extracts the top-k tokens per step.

        Args:
            packet: The NeuralesePacket to translate.

        Returns:
            TranslationResult with token trajectory and confidence metrics.
        """
        t0 = time.perf_counter()
        lm_head = self._get_lm_head()
        final_norm = self._get_final_norm()

        head_param = next(lm_head.parameters())
        device = head_param.device
        dtype = head_param.dtype

        vecs = packet.vectors.to(device=device, dtype=dtype)
        if packet.metadata.space == "hidden_layer" and final_norm is not None:
            normed = final_norm(vecs)
        else:
            normed = vecs

        logits = lm_head(normed).float()  # [K, vocab]
        probs = torch.softmax(logits, dim=-1)
        entropy_per_step = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)

        k = min(self.top_k, logits.shape[-1])
        top_vals, top_ids = torch.topk(probs, k=k, dim=-1)

        step_probes: list[dict[str, Any]] = []
        top_tokens: list[str] = []
        top1_probs: list[float] = []

        for step_idx in range(vecs.shape[0]):
            candidates = []
            for rank in range(k):
                tid = int(top_ids[step_idx, rank].item())
                prob = float(top_vals[step_idx, rank].item())
                tok_str = self.tokenizer.decode([tid], skip_special_tokens=False)
                candidates.append({"token_id": tid, "token": tok_str, "prob": round(prob, 4)})
            best_tok = candidates[0]["token"]
            top_tokens.append(best_tok)
            top1_probs.append(float(top_vals[step_idx, 0].item()))
            step_probes.append(
                {
                    "step": step_idx,
                    "entropy": round(float(entropy_per_step[step_idx].item()), 4),
                    "top_tokens": candidates,
                }
            )

        # Build concise trajectory string without consecutive duplicates
        deduped: list[str] = []
        for tok in top_tokens:
            cleaned = tok.replace("\n", "\\n").strip() or repr(tok)
            if not deduped or deduped[-1] != cleaned:
                deduped.append(cleaned)

        joined_raw = "".join(top_tokens).strip()
        english = f"Token trajectory: {' -> '.join(deduped)}" + (
            f" | Decoded stream: {joined_raw}" if joined_raw else ""
        )
        mean_conf = sum(top1_probs) / max(len(top1_probs), 1)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TranslationResult(
            method=self.method_name,
            english=english,
            confidence=round(mean_conf, 4),
            step_probes=step_probes,
            latency_ms=round(latency_ms, 2),
            metadata={"space": packet.metadata.space, "num_steps": packet.metadata.num_steps},
        )
