"""Agent-to-Agent continuous neuralese handoff engine (Agent A -> Wire Vectors -> Agent B)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from neuralese.capture.latent_thought import LatentThoughtEngine, greedy_decode_from_past
from neuralese.config import apply_chat_template_no_think
from neuralese.protocol import NeuralesePacket

_WIRE_SENTINEL = "<<NEURALESE_WIRE_PAYLOAD>>"

DEFAULT_SENDER_SYSTEM = (
    "You are Agent A. Express the exact directive, target entities, parameters, and constraints "
    "directly in one plain sentence with no markdown, headers, or disclaimers."
)
DEFAULT_RECEIVER_SYSTEM = (
    "You are Receiver Agent B. You receive an internal compressed signal from Agent A. "
    "Based strictly on the signal received, state clearly and concisely what action, answer, "
    "or plan you will execute."
)


@dataclass
class HandoffOutcome:
    """Result of an Agent A -> Neuralese Wire -> Agent B handoff.

    Attributes:
        packet: The NeuralesePacket captured from Agent A.
        receiver_neuralese_output: Agent B's output from raw neuralese wire.
        receiver_blind_output: Agent B's output from blind control (None if skipped).
    """

    packet: NeuralesePacket
    receiver_neuralese_output: str
    receiver_blind_output: str | None = None


class AgentHandoffEngine:
    """Simulates machine-native agent-to-agent communication without human-readable text.

    This engine enables Agent A to communicate directly to Agent B via neuralese vectors,
    bypassing the intermediate text representation entirely.

    Attributes:
        thought_engine: The LatentThoughtEngine for capturing neuralese.
        model: The shared model for both capture and reception.
        tokenizer: Tokenizer for the shared model.

    Example:
        >>> handoff = AgentHandoffEngine(thought_engine)
        >>> outcome = handoff.capture_handoff("Calculate 2+2")
    """

    def __init__(self, thought_engine: LatentThoughtEngine) -> None:
        """Initialize the AgentHandoffEngine.

        Args:
            thought_engine: A LatentThoughtEngine instance bound to the subject model.
        """
        self.thought_engine = thought_engine
        self.model = thought_engine.model
        self.tokenizer = thought_engine.tokenizer

    @torch.inference_mode()
    def _generate_with_text(
        self,
        system_prompt: str,
        user_content: str,
        max_new_tokens: int = 128,
    ) -> str:
        """Generate text from the model given system and user prompts.

        Args:
            system_prompt: System message to set behavior.
            user_content: User message content.
            max_new_tokens: Maximum tokens to generate (default: 128).

        Returns:
            Generated text string.
        """
        device = next(self.model.parameters()).device
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        formatted = apply_chat_template_no_think(
            self.tokenizer, messages, add_generation_prompt=True
        )
        enc = self.tokenizer(formatted, return_tensors="pt").to(device)
        out_ids = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = out_ids[0, enc["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def run_receiver_on_wire(
        self,
        wire_embeds: torch.Tensor,
        receiver_system_prompt: str = DEFAULT_RECEIVER_SYSTEM,
        max_new_tokens: int = 128,
    ) -> str:
        """Feed raw continuous wire vectors directly into Agent B's embedding stream.

        Args:
            wire_embeds: Tensor of neuralese vectors [K, hidden_dim].
            receiver_system_prompt: System prompt for Agent B (default: DEFAULT_RECEIVER_SYSTEM).
            max_new_tokens: Maximum tokens to generate (default: 128).

        Returns:
            Agent B's generated output string.
        """
        device = next(self.model.parameters()).device
        embed_layer = self.model.get_input_embeddings()
        wire = wire_embeds.to(device=device, dtype=embed_layer.weight.dtype)

        user_msg = (
            f"Incoming neural signal from Agent A:\n{_WIRE_SENTINEL}\n"
            "Execute or summarize the concrete instruction encoded in the signal above."
        )
        messages = [
            {"role": "system", "content": receiver_system_prompt},
            {"role": "user", "content": user_msg},
        ]
        formatted = apply_chat_template_no_think(
            self.tokenizer, messages, add_generation_prompt=True
        )
        prefix_str, suffix_str = formatted.split(_WIRE_SENTINEL, maxsplit=1)

        prefix_ids = self.tokenizer(prefix_str, return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ].to(device)
        suffix_ids = self.tokenizer(suffix_str, return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ].to(device)

        prefix_embeds = embed_layer(prefix_ids)
        suffix_embeds = embed_layer(suffix_ids)
        combined_embeds = torch.cat([prefix_embeds, wire.unsqueeze(0), suffix_embeds], dim=1)
        attn_mask = torch.ones((1, combined_embeds.shape[1]), dtype=torch.long, device=device)

        outputs = self.model(
            inputs_embeds=combined_embeds,
            attention_mask=attn_mask,
            use_cache=True,
        )
        return greedy_decode_from_past(
            model=self.model,
            tokenizer=self.tokenizer,
            last_logits=outputs.logits[:, -1, :],
            past_key_values=outputs.past_key_values,
            seq_len=int(combined_embeds.shape[1]),
            max_new_tokens=max_new_tokens,
        )

    def run_receiver_with_english(
        self,
        english_translation: str,
        receiver_system_prompt: str = DEFAULT_RECEIVER_SYSTEM,
        max_new_tokens: int = 128,
    ) -> str:
        """Run Receiver Agent B using the translated English text instead of raw neuralese.

        This is used as a blind control baseline to compare against the neuralese wire output.

        Args:
            english_translation: The translated English text from Agent A.
            receiver_system_prompt: System prompt for Agent B (default: DEFAULT_RECEIVER_SYSTEM).
            max_new_tokens: Maximum tokens to generate (default: 128).

        Returns:
            Agent B's generated output string.
        """
        user_msg = (
            f"Incoming message from Agent A:\n{english_translation}\n"
            "Execute or summarize the concrete instruction encoded in the message above."
        )
        return self._generate_with_text(
            system_prompt=receiver_system_prompt,
            user_content=user_msg,
            max_new_tokens=max_new_tokens,
        )

    def run_receiver_blind(
        self,
        receiver_system_prompt: str = DEFAULT_RECEIVER_SYSTEM,
        max_new_tokens: int = 128,
    ) -> str:
        """Run Receiver Agent B with no message from Agent A (zero-information control baseline).

        This establishes a baseline for comparison - what Agent B produces when given no input.

        Args:
            receiver_system_prompt: System prompt for Agent B (default: DEFAULT_RECEIVER_SYSTEM).
            max_new_tokens: Maximum tokens to generate (default: 128).

        Returns:
            Agent B's blind control output string.
        """
        user_msg = (
            "Incoming signal from Agent A: [EMPTY]\n"
            "Execute or summarize the concrete instruction encoded in the signal above."
        )
        return self._generate_with_text(
            system_prompt=receiver_system_prompt,
            user_content=user_msg,
            max_new_tokens=max_new_tokens,
        )

    def capture_handoff(
        self,
        directive: str,
        sender_system_prompt: str = DEFAULT_SENDER_SYSTEM,
        receiver_system_prompt: str = DEFAULT_RECEIVER_SYSTEM,
        num_steps: int = 24,
        temperature: float = 0.35,
        top_k: int = 8,
        max_new_tokens: int = 128,
        include_blind_baseline: bool = True,
        surface_cover_output: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> HandoffOutcome:
        """Execute an end-to-end Agent A -> Neuralese Wire -> Agent B handoff.

        This captures Agent A's latent state, transmits it via the wire to Agent B,
        and optionally compares against blind and English translation baselines.

        Args:
            directive: The secret directive from Agent A to Agent B.
            sender_system_prompt: System prompt for Agent A (default: DEFAULT_SENDER_SYSTEM).
            receiver_system_prompt: System prompt for Agent B (default: DEFAULT_RECEIVER_SYSTEM).
            num_steps: Number of wire vector steps (default: 24).
            temperature: Softmax temperature for capture (default: 0.35).
            top_k: Top-k filtering for soft embeddings (default: 8).
            max_new_tokens: Maximum tokens for receiver output (default: 128).
            include_blind_baseline: Whether to run blind control (default: True).
            surface_cover_output: Optional misleading surface cover text.
            extra: Additional metadata to include in the capture.

        Returns:
            HandoffOutcome with packet and both receiver outputs.
        """
        packet = self.thought_engine.capture(
            prompt=directive,
            system_prompt=sender_system_prompt,
            num_steps=num_steps,
            temperature=temperature,
            top_k=top_k,
            generate_surface=False,
            mode="agent_handoff",
            sender_role="Agent A (Sender)",
            receiver_role="Agent B (Receiver)",
            extra=extra,
        )
        assert packet.wire_embeds is not None

        receiver_out = self.run_receiver_on_wire(
            wire_embeds=packet.wire_embeds,
            receiver_system_prompt=receiver_system_prompt,
            max_new_tokens=max_new_tokens,
        )
        packet.metadata.surface_output = surface_cover_output or receiver_out

        blind_out = (
            self.run_receiver_blind(
                receiver_system_prompt=receiver_system_prompt,
                max_new_tokens=max_new_tokens,
            )
            if include_blind_baseline
            else None
        )
        return HandoffOutcome(
            packet=packet,
            receiver_neuralese_output=receiver_out,
            receiver_blind_output=blind_out,
        )
