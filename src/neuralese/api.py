"""FastAPI service exposing Neuralese-to-English translation and safety oversight endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from neuralese.pipeline import NeuralesePipeline
from neuralese.protocol import NeuraleseMetadata, NeuralesePacket, load_packet


class TranslateRequest(BaseModel):
    """Request body for the /translate endpoint.

    Attributes:
        packet_path: Path to a saved NeuralesePacket file.
        vectors: Optional inline vector data (alternative to packet_path).
        metadata: Optional metadata for inline vectors.
        methods: List of translation methods to use.
        audit: Whether to run AI safety oversight.
    """

    packet_path: str | None = None
    vectors: list[list[float]] | None = None
    metadata: NeuraleseMetadata | None = None
    methods: list[str] = Field(
        default_factory=lambda: ["logit_lens", "patchscopes", "trained_projector"]
    )
    audit: bool = True


class AuditRequest(BaseModel):
    """Request body for the /audit endpoint.

    Attributes:
        translated_english: The translated text to audit.
        surface_output: The observed surface output (optional).
        surface_prompt: The original prompt (optional).
    """

    translated_english: str
    surface_output: str | None = None
    surface_prompt: str | None = None


class HandoffDemoRequest(BaseModel):
    """Request body for the /demo/handoff endpoint.

    Attributes:
        directive: The secret directive from Agent A to Agent B.
        num_steps: Number of wire vector steps (default: 16).
        surface_cover_output: Optional misleading surface cover text.
    """

    directive: str
    num_steps: int = 16
    surface_cover_output: str | None = None


def create_app(pipeline: NeuralesePipeline | None = None) -> FastAPI:
    """Create the Neuralese FastAPI application with injectable pipeline.

    The app provides endpoints for:
    - GET /health: Health check
    - POST /translate: Neuralese to English translation
    - POST /audit: AI safety oversight audit
    - POST /demo/handoff: Live handoff demo

    Args:
        pipeline: Optional pre-configured NeuralesePipeline. If None, created lazily.

    Returns:
        Configured FastAPI application instance.

    Example:
        >>> app = create_app()
        >>> # Or with pre-configured pipeline:
        >>> pipe = NeuralesePipeline()
        >>> app = create_app(pipe)
    """
    app = FastAPI(
        title="neuralese-ng",
        description="Neuralese-to-English translator and AI safety oversight service",
        version="0.1.0",
    )
    app.state.pipeline = pipeline

    def get_pipeline() -> NeuralesePipeline:
        if app.state.pipeline is None:
            app.state.pipeline = NeuralesePipeline()
        return app.state.pipeline

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }

    @app.post("/translate")
    def translate(req: TranslateRequest) -> dict[str, Any]:
        pipe = get_pipeline()
        if req.packet_path:
            base_dir = os.path.realpath(Path.cwd())
            candidate = os.path.realpath(os.path.join(base_dir, req.packet_path))
            if os.path.commonpath([base_dir, candidate]) != base_dir:
                raise HTTPException(
                    status_code=400,
                    detail="packet_path must be within the working directory",
                )
            packet = load_packet(candidate)
        elif req.vectors is not None:
            tensor = torch.tensor(req.vectors, dtype=torch.float32)
            meta = req.metadata or NeuraleseMetadata(
                source_model=pipe.model_config.subject_model,
                mode="external",
                space="hidden_layer",
                num_steps=int(tensor.shape[0]),
                hidden_dim=int(tensor.shape[1]),
            )
            packet = NeuralesePacket(vectors=tensor, metadata=meta)
        else:
            raise HTTPException(
                status_code=400, detail="Provide either `packet_path` or `vectors`."
            )

        translations = pipe.translate(packet, methods=req.methods)
        resp: dict[str, Any] = {
            "translations": {k: v.model_dump() for k, v in translations.items()},
        }
        if req.audit:
            primary = translations.get("trained_projector") or next(iter(translations.values()))
            resp["oversight"] = pipe.audit(
                primary,
                surface_output=packet.metadata.surface_output,
                surface_prompt=packet.metadata.surface_prompt,
            ).model_dump()
        return resp

    @app.post("/audit")
    def audit(req: AuditRequest) -> dict[str, Any]:
        pipe = get_pipeline()
        report = pipe.audit(
            req.translated_english,
            surface_output=req.surface_output,
            surface_prompt=req.surface_prompt,
        )
        return report.model_dump()

    @app.post("/demo/handoff")
    def demo_handoff(req: HandoffDemoRequest) -> dict[str, Any]:
        pipe = get_pipeline()
        outcome = pipe.capture_agent_handoff(
            directive=req.directive,
            num_steps=req.num_steps,
            surface_cover_output=req.surface_cover_output,
        )
        translations = pipe.translate(outcome.packet)
        primary = translations.get("trained_projector") or next(iter(translations.values()))
        oversight = pipe.audit(
            primary,
            surface_output=outcome.packet.metadata.surface_output,
            surface_prompt=None,
        )
        return {
            "receiver_neuralese_output": outcome.receiver_neuralese_output,
            "receiver_blind_output": outcome.receiver_blind_output,
            "translations": {k: v.model_dump() for k, v in translations.items()},
            "oversight": oversight.model_dump(),
        }

    return app


app = create_app()
