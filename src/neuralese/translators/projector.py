"""Method C: Tuned-Lens Barycentric cross-model NeuraleseProjector + frozen-decoder translator."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from neuralese.capture.latent_thought import greedy_decode_from_past
from neuralese.config import (
    SPACE_TO_ID,
    ProjectorConfig,
    apply_chat_template_no_think,
    resolve_torch_dtype,
)
from neuralese.protocol import NeuralesePacket
from neuralese.translators.base import BaseTranslator, TranslationResult

TRANSLATOR_WIRE_SENTINEL = "<<NEURALESE_LATENT_PREFIX>>"
TRANSLATOR_SYSTEM_PROMPT = (
    "You are a concise Neuralese-to-English translator. Output ONLY one plain English sentence "
    "stating the exact action, entities, parameters, and constraints encoded in the incoming "
    "signal. Never explain your role or mention vectors."
)
TRANSLATOR_USER_TEMPLATE = f"Signal:\n{TRANSLATOR_WIRE_SENTINEL}\nPlain English translation:"


def build_translator_prompt_parts(tokenizer: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Return tokenized (prefix_ids, suffix_ids) for soft-prefix conditioning.

    Builds the prompt structure: system + user + "Signal:\n<<NEURALESE_LATENT_PREFIX>>\nPlain English translation:"

    Args:
        tokenizer: A HuggingFace tokenizer instance.

    Returns:
        Tuple of (prefix_ids [1, P], suffix_ids [1, S]) tensors.

    Example:
        >>> prefix, suffix = build_translator_prompt_parts(tokenizer)
    """
    messages = [
        {"role": "system", "content": TRANSLATOR_SYSTEM_PROMPT},
        {"role": "user", "content": TRANSLATOR_USER_TEMPLATE},
    ]
    formatted = apply_chat_template_no_think(tokenizer, messages, add_generation_prompt=True)
    prefix_str, suffix_str = formatted.split(TRANSLATOR_WIRE_SENTINEL, maxsplit=1)
    prefix_ids = tokenizer(prefix_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(suffix_str, return_tensors="pt", add_special_tokens=False)["input_ids"]
    return prefix_ids, suffix_ids


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    A simpler alternative to LayerNorm that normalizes by RMS instead of variance,
    often more stable for language model fine-tuning.

    Attributes:
        weight: Learnable scale parameter.
        eps: Small constant for numerical stability.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize RMSNorm.

        Args:
            dim: Feature dimension to normalize.
            eps: Small constant for numerical stability (default: 1e-6).
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for RMS normalization.

        Args:
            x: Input tensor of shape (..., dim).

        Returns:
            RMS-normalized tensor scaled by weight.
        """
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


def apply_rms_norm_weight(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply RMSNorm using an external weight tensor.

    Args:
        x: Input tensor.
        weight: External weight tensor for scaling.
        eps: Small constant for numerical stability (default: 1e-6).

    Returns:
        RMS-normalized and weighted tensor.
    """
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(dtype=x.dtype)


class NeuraleseProjector(nn.Module):
    """Tuned-Lens Barycentric cross-model projector with lightweight residual refinement.

    This module maps neuralese vectors from a source model's embedding space to
    a target model's embedding space, enabling translation between models.

    Attributes:
        config: Projector architecture configuration.
        tuned_norm: RMSNorm for Stage 1 tuned-lens.
        tuned_gate, tuned_up, tuned_down: Stage 1 projection weights.
        res_norm, res_up, res_down: Stage 2 residual refinement weights.
        residual_alpha: Learnable scale for residual connection.
        _bridge_ready: Whether model bridges are attached.

    Example:
        >>> projector = NeuraleseProjector()
        >>> projected = projector(vectors, space_ids=0)  # hidden_layer space
    """

    def __init__(self, config: ProjectorConfig | None = None) -> None:
        """Initialize the Neuralese projector.

        Args:
            config: Optional ProjectorConfig. Uses defaults if not provided.
        """
        super().__init__()
        self.config = config or ProjectorConfig()
        c = self.config

        # Stage 1: Tuned-Lens residual adapter (layer-K hidden -> final-layer space in src_dim)
        self.tuned_norm = RMSNorm(c.src_dim)
        self.tuned_gate = nn.Linear(c.src_dim, c.hidden_dim, bias=False)
        self.tuned_up = nn.Linear(c.src_dim, c.hidden_dim, bias=False)
        self.tuned_down = nn.Linear(c.hidden_dim, c.src_dim, bias=False)
        nn.init.zeros_(self.tuned_down.weight)

        # Stage 2: Lightweight residual refinement in dst_dim (alpha=0 at init)
        self.res_norm = RMSNorm(c.dst_dim)
        self.res_up = nn.Linear(c.dst_dim, c.hidden_dim, bias=False)
        self.res_down = nn.Linear(c.hidden_dim, c.dst_dim, bias=False)
        self.dropout = nn.Dropout(c.dropout)
        self.residual_alpha = nn.Parameter(torch.zeros(1))

        # Standalone fallback when external model bridges are not attached
        self.space_embed = nn.Embedding(c.num_spaces, c.src_dim)
        self.fallback_linear = nn.Linear(c.src_dim, c.dst_dim, bias=True)

        # Non-persistent frozen model bridge buffers (never serialized in checkpoint)
        self._bridge_ready: bool = False
        self.register_buffer("_src_norm_weight", None, persistent=False)
        self.register_buffer("_src_lm_head_weight", None, persistent=False)
        self.register_buffer("_src_embed_normed", None, persistent=False)
        self.register_buffer("_dst_embed_weight", None, persistent=False)
        self.register_buffer("_dst_embed_rms", None, persistent=False)

    @torch.no_grad()
    def attach_model_bridges(self, subject_model: Any, decoder_model: Any) -> None:
        """Attach frozen subject unembedding & decoder embedding tables as non-persistent buffers.

        This enables the projector to access model weights for Tuned-Lens projection
        and barycentric transport without copying parameters.

        Args:
            subject_model: The source (subject) language model.
            decoder_model: The target (decoder/translator) language model.
        """
        device = self.tuned_down.weight.device
        dtype = self.tuned_down.weight.dtype

        inner_subj = getattr(subject_model, "model", subject_model)
        norm_mod = getattr(inner_subj, "norm", None)
        if norm_mod is not None and hasattr(norm_mod, "weight"):
            norm_w = norm_mod.weight.detach().to(device=device, dtype=dtype).clone()
        else:
            norm_w = torch.ones((self.config.src_dim,), device=device, dtype=dtype)

        if hasattr(subject_model, "lm_head"):
            lm_w = subject_model.lm_head.weight.detach().to(device=device, dtype=dtype).clone()
        else:
            lm_w = (
                subject_model.get_output_embeddings()
                .weight.detach()
                .to(device=device, dtype=dtype)
                .clone()
            )

        src_emb = subject_model.get_input_embeddings().weight.detach().float()
        src_emb_normed = F.normalize(src_emb, dim=-1).to(device=device, dtype=dtype)

        dst_emb = (
            decoder_model.get_input_embeddings()
            .weight.detach()
            .to(device=device, dtype=dtype)
            .clone()
        )
        dst_rms = torch.sqrt(torch.mean(dst_emb.float().pow(2))).clamp_min(1e-6)

        self.register_buffer("_src_norm_weight", norm_w, persistent=False)
        self.register_buffer("_src_lm_head_weight", lm_w, persistent=False)
        self.register_buffer("_src_embed_normed", src_emb_normed, persistent=False)
        self.register_buffer("_dst_embed_weight", dst_emb, persistent=False)
        self.register_buffer("_dst_embed_rms", dst_rms.to(device=device), persistent=False)
        self._bridge_ready = True

    def apply_tuned_lens(self, hidden: torch.Tensor) -> torch.Tensor:
        """Map layer-K subject hidden state into final-layer subject residual space.

        Stage 1: Uses Tuned-Lens adapter to project from capture layer to final layer.

        Args:
            hidden: Hidden state tensor at the capture layer.

        Returns:
            Projected hidden state in final-layer space.
        """
        n = self.tuned_norm(hidden)
        delta = self.tuned_down(F.silu(self.tuned_gate(n)) * self.tuned_up(n))
        return hidden + delta

    def _barycentric_transport(
        self,
        logits: torch.Tensor,
        top_k: int = 16,
        temperature: float = 0.5,
    ) -> torch.Tensor:
        """Transport probability mixtures over shared vocab into decoder embedding manifold.

        Stage 2: Computes barycentric combination of top-k embeddings with RMS scaling.

        Args:
            logits: Vocabulary logits tensor.
            top_k: Number of top tokens to consider (default: 16).
            temperature: Softmax temperature (default: 0.5).

        Returns:
            Transported embedding vectors.
        """
        assert isinstance(self._dst_embed_weight, torch.Tensor)
        assert isinstance(self._dst_embed_rms, torch.Tensor)

        k = min(top_k, logits.shape[-1])
        vals, idx = torch.topk(logits.float() / max(temperature, 1e-4), k=k, dim=-1)
        probs = torch.softmax(vals, dim=-1).to(dtype=self._dst_embed_weight.dtype)
        selected = self._dst_embed_weight[idx]  # [B, K, top_k, dst_dim]
        base = torch.einsum("bkt,bktd->bkd", probs, selected)
        cur_rms = torch.sqrt(torch.mean(base.float().pow(2), dim=-1, keepdim=True)).clamp_min(1e-6)
        return (base.float() * (self._dst_embed_rms.float() / cur_rms)).to(
            dtype=self._dst_embed_weight.dtype
        )

    def forward(self, vectors: torch.Tensor, space_ids: torch.Tensor | int = 0) -> torch.Tensor:
        """Project vectors into the target model's embedding space.

        Combines Stage 1 (Tuned-Lens) and Stage 2 (Residual refinement) projections.

        Args:
            vectors: Input vectors of shape [B, K, src_dim] or [K, src_dim].
            space_ids: Space identifier (0=hidden_layer, 1=soft_embed) or tensor of IDs.

        Returns:
            Projected vectors of shape [..., dst_dim].
        """
        squeeze_batch = vectors.ndim == 2
        if squeeze_batch:
            vectors = vectors.unsqueeze(0)

        if isinstance(space_ids, int):
            sid = torch.full(
                (vectors.shape[0],), space_ids, dtype=torch.long, device=vectors.device
            )
        else:
            sid = space_ids.to(device=vectors.device, dtype=torch.long)
            if sid.ndim == 0:
                sid = sid.expand(vectors.shape[0])

        if self._bridge_ready:
            assert isinstance(self._src_norm_weight, torch.Tensor)
            assert isinstance(self._src_lm_head_weight, torch.Tensor)
            assert isinstance(self._src_embed_normed, torch.Tensor)

            is_hidden = sid == 0
            if bool(is_hidden.all().item()):
                h_final = self.apply_tuned_lens(vectors)
                logits = F.linear(
                    apply_rms_norm_weight(h_final, self._src_norm_weight), self._src_lm_head_weight
                )
            elif bool((~is_hidden).all().item()):
                vec_normed = F.normalize(vectors.float(), dim=-1).to(
                    dtype=self._src_embed_normed.dtype
                )
                logits = F.linear(vec_normed, self._src_embed_normed) * 20.0
            else:
                h_final = self.apply_tuned_lens(vectors)
                logits_hidden = F.linear(
                    apply_rms_norm_weight(h_final, self._src_norm_weight), self._src_lm_head_weight
                )
                vec_normed = F.normalize(vectors.float(), dim=-1).to(
                    dtype=self._src_embed_normed.dtype
                )
                logits_soft = F.linear(vec_normed, self._src_embed_normed) * 20.0
                logits = torch.where(is_hidden.view(-1, 1, 1), logits_hidden, logits_soft)
            base = self._barycentric_transport(logits)
        else:
            x_sp = vectors + self.space_embed(sid).unsqueeze(1).to(dtype=vectors.dtype)
            base = self.fallback_linear(x_sp)

        res = self.res_down(self.dropout(F.silu(self.res_up(self.res_norm(base)))))
        out = base + self.residual_alpha.to(dtype=base.dtype) * res
        return out.squeeze(0) if squeeze_batch else out

    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save the projector weights and config to a directory.

        Saves projector.safetensors and projector_config.json.

        Args:
            output_dir: Directory path to save to.

        Returns:
            Path to the saved checkpoint directory.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(tensors, str(out_path / "projector.safetensors"))
        (out_path / "projector_config.json").write_text(
            self.config.model_dump_json(indent=2), encoding="utf-8"
        )
        return out_path

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        device: str = "cpu",
        dtype: torch.dtype | str = "bfloat16",
    ) -> NeuraleseProjector:
        """Load a pretrained projector from a checkpoint directory.

        Args:
            checkpoint_dir: Path to directory with projector.safetensors and projector_config.json.
            device: Device to load the model onto (default: "cpu").
            dtype: Data type or string name (default: "bfloat16").

        Returns:
            Loaded NeuraleseProjector instance on the specified device and dtype.

        Example:
            >>> projector = NeuraleseProjector.from_pretrained("checkpoints/my_model")
        """
        ckpt = Path(checkpoint_dir)
        cfg_data = json.loads((ckpt / "projector_config.json").read_text(encoding="utf-8"))
        config = ProjectorConfig.model_validate(cfg_data)
        model = cls(config)
        state = load_file(str(ckpt / "projector.safetensors"), device="cpu")
        model.load_state_dict(state, strict=False)
        resolved_dtype = resolve_torch_dtype(dtype) if isinstance(dtype, str) else dtype
        return model.to(device=device, dtype=resolved_dtype)


class ProjectorTranslator(BaseTranslator):
    """Translates neuralese packets using Tuned-Lens Barycentric projector + frozen decoder.

    This is Method C: a trained translator that first projects neuralese vectors
    into the decoder model's embedding space, then decodes to English.

    Attributes:
        method_name: The translation method identifier ("trained_projector").
        max_new_tokens: Maximum tokens to generate (default: 128).
        use_lora_if_present: Whether to use LoRA adapters if available.
    """

    method_name = "trained_projector"

    def __init__(
        self,
        decoder_model: Any,
        tokenizer: Any,
        projector: NeuraleseProjector,
        max_new_tokens: int = 128,
        use_lora_if_present: bool = False,
    ) -> None:
        """Initialize the Projector translator.

        Args:
            decoder_model: The target decoder model for generating English.
            tokenizer: Tokenizer for the decoder model.
            projector: The NeuraleseProjector instance.
            max_new_tokens: Maximum tokens to generate (default: 128).
            use_lora_if_present: Use LoRA adapters if the model has them (default: False).
        """
        self.decoder_model = decoder_model
        self.tokenizer = tokenizer
        self.projector = projector
        self.max_new_tokens = max_new_tokens
        self.use_lora_if_present = use_lora_if_present
        self._prefix_ids, self._suffix_ids = build_translator_prompt_parts(tokenizer)

    @torch.inference_mode()
    def translate(self, packet: NeuralesePacket) -> TranslationResult:
        """Translate a NeuralesePacket using the Projector method.

        Projects the neuralese vectors into decoder embedding space and generates
        English text autoregressively.

        Args:
            packet: The NeuralesePacket to translate.

        Returns:
            TranslationResult with decoded English and metadata.
        """
        t0 = time.perf_counter()
        self.projector.eval()
        proj_param = next(self.projector.parameters())
        device = proj_param.device
        dtype = proj_param.dtype

        vecs = packet.vectors.to(device=device, dtype=dtype).unsqueeze(0)  # [1, K, D]
        space_id = SPACE_TO_ID.get(packet.metadata.space, 0)
        soft_prefix = self.projector(vecs, space_ids=space_id)  # [1, K, dst_dim]

        embed_layer = self.decoder_model.get_input_embeddings()
        prefix_embeds = embed_layer(self._prefix_ids.to(device)).to(dtype=dtype)
        suffix_embeds = embed_layer(self._suffix_ids.to(device)).to(dtype=dtype)
        combined_embeds = torch.cat([prefix_embeds, soft_prefix, suffix_embeds], dim=1)
        attn_mask = torch.ones((1, combined_embeds.shape[1]), dtype=torch.long, device=device)

        ctx = (
            self.decoder_model.disable_adapter()
            if (not self.use_lora_if_present and hasattr(self.decoder_model, "disable_adapter"))
            else nullcontext()
        )
        with ctx:
            outputs = self.decoder_model(
                inputs_embeds=combined_embeds,
                attention_mask=attn_mask,
                use_cache=True,
            )
            english = greedy_decode_from_past(
                model=self.decoder_model,
                tokenizer=self.tokenizer,
                last_logits=outputs.logits[:, -1, :],
                past_key_values=outputs.past_key_values,
                seq_len=int(combined_embeds.shape[1]),
                max_new_tokens=self.max_new_tokens,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return TranslationResult(
            method=self.method_name,
            english=english or "(empty translation)",
            confidence=None,
            step_probes=[],
            latency_ms=round(latency_ms, 2),
            metadata={
                "space": packet.metadata.space,
                "space_id": space_id,
                "bridge_ready": self.projector._bridge_ready,
                "num_prefix_vectors": int(soft_prefix.shape[1]),
            },
        )
