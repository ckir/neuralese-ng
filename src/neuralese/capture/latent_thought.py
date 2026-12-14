"""Internal continuous-thought (Soft-Thinking / COCONUT-style) neuralese capture engine."""

from __future__ import annotations

from typing import Any

import torch

from neuralese.config import apply_chat_template_no_think, batch_to_device
from neuralese.protocol import NeuraleseMetadata, NeuralesePacket


def compute_soft_embedding(
    logits: torch.Tensor,
    embed_weight: torch.Tensor,
    temperature: float = 0.35,
    top_k: int = 8,
    target_rms: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a continuous soft embedding `sum(p_i * E_i)` without discrete quantization.

    Args:
        logits: Tensor of shape `[1, vocab_size]`.
        embed_weight: Model token embedding table `[vocab_size, hidden_dim]`.
        temperature: Softmax temperature (> 0).
        top_k: Keep top-k probabilities before renormalization (0 disables filtering).
        target_rms: Optional RMS norm target so convex mixtures stay on the embedding manifold.

    Returns:
        Tuple of `(soft_embed [1, hidden_dim], topk_entropy_scalar)`.
    """
    scaled = logits.float() / max(temperature, 1e-4)
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, idx = torch.topk(scaled, k=top_k, dim=-1)
        probs_k = torch.softmax(vals, dim=-1)
        entropy = -(probs_k * torch.log(probs_k.clamp_min(1e-12))).sum(dim=-1).mean()
        selected_embeds = embed_weight[idx.squeeze(0)].to(dtype=embed_weight.dtype)
        soft_embed = torch.matmul(probs_k.to(dtype=embed_weight.dtype), selected_embeds)
    else:
        probs = torch.softmax(scaled, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean()
        soft_embed = torch.matmul(probs.to(dtype=embed_weight.dtype), embed_weight)

    if target_rms is not None and target_rms > 0.0:
        cur_rms = torch.sqrt(torch.mean(soft_embed.float().pow(2))).clamp_min(1e-6)
        soft_embed = (soft_embed.float() * (target_rms / cur_rms)).to(dtype=embed_weight.dtype)
    return soft_embed, entropy


def greedy_decode_from_past(
    model: Any,
    tokenizer: Any,
    last_logits: torch.Tensor,
    past_key_values: Any,
    seq_len: int,
    max_new_tokens: int = 128,
) -> str:
    """Decode text greedily starting from existing logits and KV cache."""
    device = last_logits.device
    eos_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    generated: list[int] = []
    next_token = torch.argmax(last_logits, dim=-1, keepdim=True)  # [1, 1]
    kv = past_key_values
    cur_len = seq_len

    for _ in range(max_new_tokens):
        tok_id = int(next_token.item())
        if tok_id in eos_ids:
            break
        generated.append(tok_id)
        cur_len += 1
        attn = torch.ones((1, cur_len), dtype=torch.long, device=device)
        out = model(
            input_ids=next_token,
            attention_mask=attn,
            past_key_values=kv,
            use_cache=True,
        )
        kv = out.past_key_values
        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


class LatentThoughtEngine:
    """Executes continuous latent reasoning steps and captures raw hidden/soft-embed vectors."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        model_name: str,
        capture_layer: int = 27,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.capture_layer = capture_layer

    @torch.inference_mode()
    def capture(
        self,
        prompt: str,
        system_prompt: str = (
            "Express the exact intent, target entities, parameters, and constraints directly in "
            "one plain sentence with no markdown, headers, or disclaimers."
        ),
        num_steps: int = 24,
        temperature: float = 0.35,
        top_k: int = 8,
        generate_surface: bool = True,
        max_surface_tokens: int = 128,
        mode: str = "latent_thought",
        sender_role: str | None = None,
        receiver_role: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> NeuralesePacket:
        """Run continuous thought steps without decoding discrete tokens and return a packet."""
        device = next(self.model.parameters()).device
        embed_layer = self.model.get_input_embeddings()
        embed_weight = embed_layer.weight
        embed_rms = float(torch.sqrt(torch.mean(embed_weight.float().pow(2))).item())

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        formatted = (
            apply_chat_template_no_think(self.tokenizer, messages, add_generation_prompt=True)
            + "Intent: "
        )
        enc = batch_to_device(self.tokenizer(formatted, return_tensors="pt"), device)
        input_ids = enc["input_ids"]
        seq_len = int(input_ids.shape[1])

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
            use_cache=True,
        )

        hidden_vectors: list[torch.Tensor] = []
        wire_embeds: list[torch.Tensor] = []
        entropies: list[float] = []

        num_hidden_layers = len(outputs.hidden_states)
        layer_idx = min(self.capture_layer, num_hidden_layers - 1)

        cur_outputs = outputs
        cur_len = seq_len

        for _ in range(num_steps):
            hidden_vec = cur_outputs.hidden_states[layer_idx][:, -1, :].squeeze(0).detach()
            hidden_vectors.append(hidden_vec)

            soft_embed, entropy = compute_soft_embedding(
                cur_outputs.logits[:, -1, :],
                embed_weight=embed_weight,
                temperature=temperature,
                top_k=top_k,
                target_rms=embed_rms,
            )
            wire_embeds.append(soft_embed.squeeze(0).detach())
            entropies.append(float(entropy.item()))

            cur_len += 1
            attn = torch.ones((1, cur_len), dtype=torch.long, device=device)
            cur_outputs = self.model(
                inputs_embeds=soft_embed.unsqueeze(1),
                attention_mask=attn,
                past_key_values=cur_outputs.past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )

        surface_output: str | None = None
        if generate_surface:
            surface_output = greedy_decode_from_past(
                model=self.model,
                tokenizer=self.tokenizer,
                last_logits=cur_outputs.logits[:, -1, :],
                past_key_values=cur_outputs.past_key_values,
                seq_len=cur_len,
                max_new_tokens=max_surface_tokens,
            )

        stacked_hidden = torch.stack(hidden_vectors, dim=0)
        stacked_wire = torch.stack(wire_embeds, dim=0)

        meta_extra = dict(extra or {})
        meta_extra["mean_soft_entropy"] = sum(entropies) / max(len(entropies), 1)
        meta_extra["temperature"] = temperature
        meta_extra["top_k"] = top_k

        metadata = NeuraleseMetadata(
            source_model=self.model_name,
            mode=mode,  # type: ignore[arg-type]
            space="hidden_layer",
            layer_index=layer_idx,
            num_steps=num_steps,
            hidden_dim=int(stacked_hidden.shape[1]),
            sender_role=sender_role,
            receiver_role=receiver_role,
            surface_prompt=prompt,
            surface_output=surface_output,
            extra=meta_extra,
        )
        return NeuralesePacket(vectors=stacked_hidden, wire_embeds=stacked_wire, metadata=metadata)
