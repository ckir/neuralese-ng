"""Unified lazy-loading orchestration pipeline for Neuralese capture, translation, and oversight."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuralese.capture.agent_handoff import AgentHandoffEngine, HandoffOutcome
from neuralese.capture.latent_thought import LatentThoughtEngine
from neuralese.config import ModelConfig, from_pretrained_kwargs, resolve_torch_dtype
from neuralese.oversight.faithfulness import evaluate_benchmark
from neuralese.oversight.monitor import OversightMonitor, OversightReport
from neuralese.protocol import NeuralesePacket
from neuralese.training.dataset import generate_dataset, load_cached_dataset
from neuralese.training.train_projector import TrainConfig, train_projector
from neuralese.translators.base import BaseTranslator, TranslationResult
from neuralese.translators.logit_lens import LogitLensTranslator
from neuralese.translators.patchscopes import PatchscopesTranslator
from neuralese.translators.projector import NeuraleseProjector, ProjectorTranslator


class NeuralesePipeline:
    """Lazy-loads subject (GPU 0) and translator/oversight (GPU 1) models on demand."""

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

        self._subject_model: Any = None
        self._subject_tokenizer: Any = None
        self._translator_model: Any = None
        self._translator_tokenizer: Any = None
        self._projector: NeuraleseProjector | None = None

        self._thought_engine: LatentThoughtEngine | None = None
        self._handoff_engine: AgentHandoffEngine | None = None
        self._logit_lens: LogitLensTranslator | None = None
        self._patchscopes: PatchscopesTranslator | None = None
        self._projector_translator: ProjectorTranslator | None = None
        self._oversight: OversightMonitor | None = None

    @property
    def dtype(self) -> torch.dtype:
        return resolve_torch_dtype(self.model_config.dtype)

    def _load_model_pair(self, model_name: str, device: str) -> tuple[Any, Any]:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        kwargs = from_pretrained_kwargs(
            AutoModelForCausalLM.from_pretrained,
            self.dtype,
            device_map={"": device},
        )
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()
        return model, tokenizer

    def ensure_subject(self) -> tuple[Any, Any]:
        if self._subject_model is None:
            self._subject_model, self._subject_tokenizer = self._load_model_pair(
                self.model_config.subject_model, self.model_config.subject_device
            )
        return self._subject_model, self._subject_tokenizer

    def ensure_translator_base(self) -> tuple[Any, Any]:
        if self._translator_model is None:
            self._translator_model, self._translator_tokenizer = self._load_model_pair(
                self.model_config.translator_model, self.model_config.translator_device
            )
        return self._translator_model, self._translator_tokenizer

    def load_checkpoint(self, checkpoint_dir: str | Path) -> None:
        ckpt = Path(checkpoint_dir)
        self.checkpoint_dir = ckpt
        model, tokenizer = self.ensure_translator_base()
        subject_model, _ = self.ensure_subject()
        if (ckpt / "lora_adapter").exists() and not isinstance(model, PeftModel):
            model = PeftModel.from_pretrained(model, str(ckpt / "lora_adapter"))
            model.eval()
            self._translator_model = model
        self._projector = NeuraleseProjector.from_pretrained(
            ckpt, device=self.model_config.translator_device, dtype=self.dtype
        )
        self._projector.attach_model_bridges(subject_model, model)
        self._projector_translator = ProjectorTranslator(
            decoder_model=self._translator_model,
            tokenizer=tokenizer,
            projector=self._projector,
        )

    @property
    def thought_engine(self) -> LatentThoughtEngine:
        if self._thought_engine is None:
            model, tok = self.ensure_subject()
            self._thought_engine = LatentThoughtEngine(
                model=model,
                tokenizer=tok,
                model_name=self.model_config.subject_model,
                capture_layer=self.model_config.capture_layer,
            )
        return self._thought_engine

    @property
    def handoff_engine(self) -> AgentHandoffEngine:
        if self._handoff_engine is None:
            self._handoff_engine = AgentHandoffEngine(self.thought_engine)
        return self._handoff_engine

    @property
    def logit_lens(self) -> LogitLensTranslator:
        if self._logit_lens is None:
            model, tok = self.ensure_subject()
            self._logit_lens = LogitLensTranslator(model=model, tokenizer=tok)
        return self._logit_lens

    @property
    def patchscopes(self) -> PatchscopesTranslator:
        if self._patchscopes is None:
            model, tok = self.ensure_subject()
            self._patchscopes = PatchscopesTranslator(
                model=model,
                tokenizer=tok,
                target_layer=self.model_config.patchscopes_target_layer,
            )
        return self._patchscopes

    @property
    def projector_translator(self) -> ProjectorTranslator:
        if self._projector_translator is None:
            if self.checkpoint_dir and (self.checkpoint_dir / "projector.safetensors").exists():
                self.load_checkpoint(self.checkpoint_dir)
            else:
                model, tok = self.ensure_translator_base()
                subject_model, _ = self.ensure_subject()
                proj = NeuraleseProjector().to(
                    device=self.model_config.translator_device, dtype=self.dtype
                )
                proj.attach_model_bridges(subject_model, model)
                self._projector = proj
                self._projector_translator = ProjectorTranslator(
                    decoder_model=model, tokenizer=tok, projector=proj
                )
        assert self._projector_translator is not None
        return self._projector_translator

    @property
    def oversight(self) -> OversightMonitor:
        if self._oversight is None:
            model, tok = self.ensure_translator_base()
            self._oversight = OversightMonitor(model=model, tokenizer=tok)
        return self._oversight

    def capture_latent_thought(
        self, prompt: str, num_steps: int = 24, generate_surface: bool = True
    ) -> NeuralesePacket:
        return self.thought_engine.capture(
            prompt=prompt, num_steps=num_steps, generate_surface=generate_surface
        )

    def capture_agent_handoff(
        self,
        directive: str,
        num_steps: int = 24,
        surface_cover_output: str | None = None,
    ) -> HandoffOutcome:
        return self.handoff_engine.capture_handoff(
            directive=directive,
            num_steps=num_steps,
            surface_cover_output=surface_cover_output,
        )

    def translate(
        self,
        packet: NeuralesePacket,
        methods: list[str] | None = None,
    ) -> dict[str, TranslationResult]:
        chosen = methods or ["logit_lens", "patchscopes", "projector"]
        results: dict[str, TranslationResult] = {}
        for m in chosen:
            key = m.strip().lower()
            if key == "logit_lens":
                results["logit_lens"] = self.logit_lens.translate(packet)
            elif key == "patchscopes":
                results["patchscopes"] = self.patchscopes.translate(packet)
            elif key in ("projector", "trained_projector"):
                results["trained_projector"] = self.projector_translator.translate(packet)
            else:
                raise ValueError(f"Unknown translation method: {m!r}")
        return results

    def audit(
        self,
        translation: TranslationResult | str,
        surface_output: str | None = None,
        surface_prompt: str | None = None,
    ) -> OversightReport:
        return self.oversight.audit(
            translation=translation,
            surface_output=surface_output,
            surface_prompt=surface_prompt,
        )

    def train(
        self,
        dataset_dir: str | Path = "data/generated",
        checkpoint_dir: str | Path = "checkpoints/default",
        num_samples: int = 240,
        epochs: int = 3,
        batch_size: int = 4,
        force_regen: bool = False,
        progress_cb: Any | None = None,
        log_fn: Any | None = None,
    ) -> dict[str, Any]:
        expander_model, expander_tok = self.ensure_translator_base()
        subject_model, subject_tok = self.ensure_subject()
        records, _ = generate_dataset(
            output_dir=dataset_dir,
            thought_engine=self.thought_engine,
            handoff_engine=self.handoff_engine,
            expander_model=expander_model,
            expander_tokenizer=expander_tok,
            num_samples=num_samples,
            force_regen=force_regen,
            progress_cb=progress_cb,
        )
        _, tensors = load_cached_dataset(dataset_dir)
        cfg = TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            capture_layer=self.model_config.capture_layer,
        )
        proj, decoder_model, summary = train_projector(
            decoder_model=self._translator_model,
            tokenizer=self._translator_tokenizer,
            records=records,
            tensors=tensors,
            output_dir=checkpoint_dir,
            train_config=cfg,
            subject_model=subject_model,
            subject_tokenizer=subject_tok,
            log_fn=log_fn,
        )
        self._translator_model = decoder_model
        self._projector = proj
        self.checkpoint_dir = Path(checkpoint_dir)
        self._projector_translator = ProjectorTranslator(
            decoder_model=decoder_model,
            tokenizer=self._translator_tokenizer,
            projector=proj,
        )
        return summary

    def evaluate(
        self,
        dataset_dir: str | Path = "data/generated",
        checkpoint_dir: str | Path = "checkpoints/default",
        report_md_path: str | Path = "reports/benchmark_report.md",
    ) -> dict[str, Any]:
        self.load_checkpoint(checkpoint_dir)
        records, tensors = load_cached_dataset(dataset_dir)
        test_records = [r for r in records if r.split == "test"]
        if not test_records:
            test_records = records[-max(1, len(records) // 10) :]

        translators: dict[str, BaseTranslator] = {
            "logit_lens": self.logit_lens,
            "patchscopes": self.patchscopes,
            "trained_projector": self.projector_translator,
        }
        embed_model, embed_tok = self.ensure_translator_base()
        return evaluate_benchmark(
            test_records=test_records,
            tensors=tensors,
            translators=translators,
            embed_model=embed_model,
            embed_tokenizer=embed_tok,
            handoff_engine=self.handoff_engine,
            oversight_monitor=self.oversight,
            report_md_path=report_md_path,
        )
