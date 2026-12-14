"""Two-stage Tuned-Lens Barycentric + frozen-decoder training for NeuraleseProjector."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from torch.utils.data import DataLoader, Dataset

from neuralese.config import SPACE_TO_ID, ProjectorConfig
from neuralese.training.dataset import DatasetRecord
from neuralese.translators.projector import (
    NeuraleseProjector,
    apply_rms_norm_weight,
    build_translator_prompt_parts,
)

# Diverse domain calibration texts (strictly disjoint from val/test prompts)
_CALIBRATION_CORPUS: tuple[str, ...] = (
    "Analyze the time complexity of Dijkstra's algorithm with a binary heap versus a Fibonacci heap.",
    "Refactor the Python FastAPI service to stream chunked responses with proper timeout handling.",
    "Configure mutual TLS between Kubernetes ingress pods and the internal billing gRPC backend.",
    "Audit IAM permissions to ensure service accounts follow strict least-privilege read-only roles.",
    "Detect anomalous outbound DNS TXT exfiltration traffic and isolate compromised container workloads.",
    "Coordinate multi-agent task handoffs using signed capability tokens and verifiable audit logs.",
    "Calculate posterior probabilities using Bayes theorem given sensitivity, specificity, and base rate.",
    "Optimize PostgreSQL query latency by adding a composite B-tree index and eliminating N+1 joins.",
    "Verify cryptographic signatures before executing remote firmware or configuration updates.",
    "Quarantine suspicious processes while preserving volatile memory snapshots for incident response.",
    "Balance GPU cluster scheduling across distributed training jobs without exceeding memory quotas.",
    "Prevent SSRF attacks by blocking link-local metadata endpoints and validating outbound URLs.",
)


class TrainConfig(BaseModel):
    """Hyperparameters for two-stage Tuned-Lens + frozen-decoder training.

    Attributes:
        epochs: Number of training epochs (default: 3).
        batch_size: Training batch size (default: 4).
        grad_accum_steps: Gradient accumulation steps (default: 4).
        tuned_stage1_steps: Stage 1 Tuned-Lens training steps (default: 150).
        tuned_stage1_batch: Stage 1 batch size (default: 256).
        tuned_stage1_lr: Stage 1 learning rate (default: 1e-3).
        tuned_stage2_lr: Stage 2 fine-tuning learning rate (default: 2e-5).
        residual_lr: Residual refinement learning rate (default: 1e-4).
        weight_decay: Weight decay for optimizer (default: 0.05).
        warmup_ratio: Warmup ratio for LR scheduler (default: 0.1).
        max_grad_norm: Maximum gradient norm for clipping (default: 1.0).
        use_both_spaces: Whether to use both hidden_layer and soft_embed (default: True).
        capture_layer: Layer index for capture (default: 27).
        seed: Random seed for reproducibility (default: 42).
    """

    epochs: int = 3
    batch_size: int = 4
    grad_accum_steps: int = 4
    tuned_stage1_steps: int = 150
    tuned_stage1_batch: int = 256
    tuned_stage1_lr: float = 1e-3
    tuned_stage2_lr: float = 2e-5
    residual_lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    use_both_spaces: bool = True
    capture_layer: int = 27
    seed: int = 42


@dataclass
class _PairItem:
    vectors: torch.Tensor
    space_id: int
    target_ids: torch.Tensor


class _NeuralesePairDataset(Dataset[_PairItem]):
    """Pairs captured neuralese vectors with tokenized ground-truth English targets."""

    def __init__(
        self,
        records: list[DatasetRecord],
        tensors: dict[str, torch.Tensor],
        tokenizer: Any,
        use_both_spaces: bool = True,
    ) -> None:
        self.items: list[_PairItem] = []
        eos_id = tokenizer.eos_token_id
        for rec in records:
            target_toks = tokenizer(
                rec.ground_truth_english, add_special_tokens=False, truncation=True, max_length=160
            )["input_ids"]
            if eos_id is not None:
                target_toks = target_toks + [int(eos_id)]
            target_tensor = torch.tensor(target_toks, dtype=torch.long)

            if rec.hidden_key in tensors:
                self.items.append(
                    _PairItem(
                        vectors=tensors[rec.hidden_key],
                        space_id=SPACE_TO_ID["hidden_layer"],
                        target_ids=target_tensor,
                    )
                )
            if use_both_spaces and rec.soft_key and rec.soft_key in tensors:
                self.items.append(
                    _PairItem(
                        vectors=tensors[rec.soft_key],
                        space_id=SPACE_TO_ID["soft_embed"],
                        target_ids=target_tensor,
                    )
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> _PairItem:
        return self.items[idx]


def _collate_batch(batch: list[_PairItem], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Collate a batch of _PairItem objects into padded tensors.

    Args:
        batch: List of _PairItem objects.
        pad_token_id: Token ID for padding.

    Returns:
        Dictionary with padded tensors for vectors, masks, and targets.
    """
    max_k = max(item.vectors.shape[0] for item in batch)
    dim = batch[0].vectors.shape[1]
    max_t = max(item.target_ids.shape[0] for item in batch)

    vecs = torch.zeros((len(batch), max_k, dim), dtype=batch[0].vectors.dtype)
    vec_mask = torch.zeros((len(batch), max_k), dtype=torch.long)
    space_ids = torch.zeros((len(batch),), dtype=torch.long)
    target_ids = torch.full((len(batch), max_t), pad_token_id, dtype=torch.long)
    target_mask = torch.zeros((len(batch), max_t), dtype=torch.long)

    for i, item in enumerate(batch):
        k = item.vectors.shape[0]
        t = item.target_ids.shape[0]
        vecs[i, :k] = item.vectors
        vec_mask[i, :k] = 1
        space_ids[i] = item.space_id
        target_ids[i, :t] = item.target_ids
        target_mask[i, :t] = 1

    return {
        "vectors": vecs,
        "vec_mask": vec_mask,
        "space_ids": space_ids,
        "target_ids": target_ids,
        "target_mask": target_mask,
    }


@torch.inference_mode()
def collect_tuned_lens_pairs(
    subject_model: Any,
    subject_tokenizer: Any,
    texts: list[str],
    capture_layer: int = 27,
    max_tokens: int = 12000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect paired (layer-K hidden state, final-layer hidden state) tokens from subject LLM.

    This is used for Stage 1 Tuned-Lens training to learn the projection from
    capture layer to final layer.

    Args:
        subject_model: The subject language model.
        subject_tokenizer: Tokenizer for the subject model.
        texts: List of texts to process.
        capture_layer: Layer index to capture from (default: 27).
        max_tokens: Maximum total tokens to collect (default: 12000).

    Returns:
        Tuple of (hidden_states, final_states) tensors.

    Example:
        >>> h_src, h_final = collect_tuned_lens_pairs(model, tokenizer, ["Hello world"])
    """
    subj_device = next(subject_model.parameters()).device
    h_src_chunks: list[torch.Tensor] = []
    h_fin_chunks: list[torch.Tensor] = []
    collected = 0

    for text in texts:
        if collected >= max_tokens:
            break
        enc = subject_tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 2:
            continue
        out = subject_model(
            input_ids=input_ids.to(subj_device),
            attention_mask=enc["attention_mask"].to(subj_device),
            output_hidden_states=True,
            use_cache=False,
        )
        layer_idx = min(capture_layer, len(out.hidden_states) - 1)
        h_k = out.hidden_states[layer_idx][0].detach().cpu()
        h_final = out.hidden_states[-1][0].detach().cpu()
        h_src_chunks.append(h_k)
        h_fin_chunks.append(h_final)
        collected += int(h_k.shape[0])

    return torch.cat(h_src_chunks, dim=0)[:max_tokens], torch.cat(h_fin_chunks, dim=0)[:max_tokens]


def _fit_tuned_lens_stage1(
    projector: NeuraleseProjector,
    h_src: torch.Tensor,
    h_final: torch.Tensor,
    cfg: TrainConfig,
) -> dict[str, float]:
    """Train the Tuned-Lens residual adapter to map layer-K hidden states to final-layer space.

    Stage 1 training optimizes the Tuned-Lens adapter to minimize cosine distance
    between projected and target hidden states.

    Args:
        projector: The NeuraleseProjector to train.
        h_src: Source hidden states from capture layer.
        h_final: Target final-layer hidden states.
        cfg: Training configuration.

    Returns:
        Dictionary with training metrics (cosine before/after, pairs count).
    """
    device = projector.tuned_down.weight.device
    dtype = projector.tuned_down.weight.dtype

    n_total = h_src.shape[0]
    n_eval = max(1, n_total // 10)
    n_train = max(1, n_total - n_eval)

    x_train = h_src[:n_train].to(device=device, dtype=dtype)
    y_train = h_final[:n_train].to(device=device, dtype=dtype)
    x_eval = h_src[n_train:].to(device=device, dtype=dtype)
    y_eval = h_final[n_train:].to(device=device, dtype=dtype)

    with torch.no_grad():
        cos_before = float(
            F.cosine_similarity(x_eval.float(), y_eval.float(), dim=-1).mean().item()
        )

    tuned_params = (
        list(projector.tuned_norm.parameters())
        + list(projector.tuned_gate.parameters())
        + list(projector.tuned_up.parameters())
        + list(projector.tuned_down.parameters())
    )
    opt = torch.optim.AdamW(tuned_params, lr=cfg.tuned_stage1_lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.tuned_stage1_steps)

    norm_w = projector._src_norm_weight
    lm_w = projector._src_lm_head_weight
    assert isinstance(norm_w, torch.Tensor) and isinstance(lm_w, torch.Tensor)

    projector.train()
    bsz = min(cfg.tuned_stage1_batch, n_train)
    for _step in range(cfg.tuned_stage1_steps):
        idx = torch.randint(0, n_train, (bsz,), device=device)
        xb = x_train[idx]
        yb = y_train[idx]

        pred = projector.apply_tuned_lens(xb)
        cos_loss = 1.0 - F.cosine_similarity(pred.float(), yb.float(), dim=-1).mean()
        pred_rms = torch.sqrt(torch.mean(pred.float().pow(2), dim=-1))
        tgt_rms = torch.sqrt(torch.mean(yb.float().pow(2), dim=-1))
        rms_loss = F.smooth_l1_loss(pred_rms, tgt_rms)

        # KL divergence against final-layer logits on a 64-token sub-batch
        sub_n = min(64, bsz)
        pred_logits = F.linear(apply_rms_norm_weight(pred[:sub_n], norm_w), lm_w).float()
        with torch.no_grad():
            tgt_logits = F.linear(apply_rms_norm_weight(yb[:sub_n], norm_w), lm_w).float()
            tgt_probs = F.softmax(tgt_logits, dim=-1)
        kl_loss = F.kl_div(F.log_softmax(pred_logits, dim=-1), tgt_probs, reduction="batchmean")

        loss = cos_loss + 0.1 * rms_loss + 0.25 * kl_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tuned_params, 1.0)
        opt.step()
        sched.step()

    projector.eval()
    with torch.no_grad():
        pred_eval = projector.apply_tuned_lens(x_eval)
        cos_after = float(
            F.cosine_similarity(pred_eval.float(), y_eval.float(), dim=-1).mean().item()
        )
    return {
        "tuned_lens_cosine_before": round(cos_before, 4),
        "tuned_lens_cosine_after": round(cos_after, 4),
        "tuned_lens_pairs": int(n_total),
    }


def _compute_batch_loss(
    decoder_model: Any,
    projector: NeuraleseProjector,
    prefix_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute the training loss for a batch.

    Uses cross-entropy loss with the target text shifted by prefix+projection+suffix.

    Args:
        decoder_model: The frozen decoder model.
        projector: The NeuraleseProjector for Stage 2.
        prefix_ids: Token IDs for the prompt prefix.
        suffix_ids: Token IDs for the response suffix.
        batch: Batch dictionary with vectors, masks, and targets.
        device: Device for tensor computations.
        dtype: Data type for computations.

    Returns:
        Loss tensor.
    """
    bsz = batch["vectors"].shape[0]
    embed_layer = decoder_model.get_input_embeddings()

    vectors = batch["vectors"].to(device=device, dtype=dtype)
    vec_mask = batch["vec_mask"].to(device=device)
    space_ids = batch["space_ids"].to(device=device)
    target_ids = batch["target_ids"].to(device=device)
    target_mask = batch["target_mask"].to(device=device)

    soft_prefix = projector(vectors, space_ids=space_ids)  # [B, K, dst_dim]
    prefix_embeds = embed_layer(prefix_ids.to(device)).to(dtype=dtype).expand(bsz, -1, -1)
    suffix_embeds = embed_layer(suffix_ids.to(device)).to(dtype=dtype).expand(bsz, -1, -1)
    target_embeds = embed_layer(target_ids).to(dtype=dtype)

    inputs_embeds = torch.cat([prefix_embeds, soft_prefix, suffix_embeds, target_embeds], dim=1)

    ones_p = torch.ones((bsz, prefix_embeds.shape[1]), dtype=torch.long, device=device)
    ones_s = torch.ones((bsz, suffix_embeds.shape[1]), dtype=torch.long, device=device)
    attention_mask = torch.cat([ones_p, vec_mask, ones_s, target_mask], dim=1)

    ignore_prefix = torch.full(
        (bsz, prefix_embeds.shape[1] + soft_prefix.shape[1] + suffix_embeds.shape[1]),
        -100,
        dtype=torch.long,
        device=device,
    )
    target_labels = target_ids.masked_fill(target_mask == 0, -100)
    labels = torch.cat([ignore_prefix, target_labels], dim=1)

    outputs = decoder_model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=labels,
        use_cache=False,
    )
    return outputs.loss


def _eval_loader(
    decoder_model: Any,
    projector: NeuraleseProjector,
    prefix_ids: torch.Tensor,
    suffix_ids: torch.Tensor,
    val_loader: DataLoader[_PairItem],
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    """Evaluate the loss on a validation loader.

    Args:
        decoder_model: The frozen decoder model.
        projector: The NeuraleseProjector.
        prefix_ids: Token IDs for the prompt prefix.
        suffix_ids: Token IDs for the response suffix.
        val_loader: Validation data loader.
        device: Device for tensor computations.
        dtype: Data type for computations.

    Returns:
        Mean validation loss.
    """
    projector.eval()
    total = 0.0
    steps = 0
    with torch.inference_mode():
        for batch in val_loader:
            vloss = _compute_batch_loss(
                decoder_model, projector, prefix_ids, suffix_ids, batch, device=device, dtype=dtype
            )
            total += float(vloss.item())
            steps += 1
    return total / max(steps, 1)


def train_projector(
    decoder_model: Any,
    tokenizer: Any,
    records: list[DatasetRecord],
    tensors: dict[str, torch.Tensor],
    output_dir: str | Path,
    projector_config: ProjectorConfig | None = None,
    train_config: TrainConfig | None = None,
    subject_model: Any | None = None,
    subject_tokenizer: Any | None = None,
    log_fn: Any | None = None,
) -> tuple[NeuraleseProjector, Any, dict[str, Any]]:
    """Stage 1 Tuned-Lens Barycentric alignment + Stage 2 frozen-decoder residual training.

    Training pipeline:
    1. (Optional) Stage 1: Train Tuned-Lens adapter using layer-K vs final-layer pairs
    2. Stage 2: Train residual refinement via cross-entropy on decoder

    Args:
        decoder_model: The target decoder model (frozen during Stage 2).
        tokenizer: Tokenizer for the decoder model.
        records: List of DatasetRecord objects with ground truth.
        tensors: Dictionary of captured tensor data.
        output_dir: Directory to save checkpoints.
        projector_config: Optional ProjectorConfig (uses defaults if not provided).
        train_config: Optional TrainConfig (uses defaults if not provided).
        subject_model: Optional subject model for Stage 1 bridge attachment.
        subject_tokenizer: Optional tokenizer for subject model.
        log_fn: Optional callback for logging (receives stats dict each epoch).

    Returns:
        Tuple of (trained NeuraleseProjector, final decoder model, training summary).

    Example:
        >>> projector, model, summary = train_projector(decoder, tokenizer, records, tensors, "checkpoints/my_model")
        >>> print(f"Best val loss: {summary['best_val_loss']}")
    """
    cfg = train_config or TrainConfig()
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    device = next(decoder_model.parameters()).device
    dtype = next(decoder_model.parameters()).dtype

    # Freeze decoder LLM completely so it cannot memorize dataset phrasing
    for param in decoder_model.parameters():
        param.requires_grad_(False)
    decoder_model.eval()

    proj_cfg = projector_config or ProjectorConfig(
        src_dim=records[0].hidden_dim,
        dst_dim=int(decoder_model.config.hidden_size),
    )
    projector = NeuraleseProjector(proj_cfg).to(device=device, dtype=dtype)

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split == "val"] or train_recs[
        : max(1, len(train_recs) // 8)
    ]

    stage1_metrics: dict[str, float] = {}
    if subject_model is not None and subject_tokenizer is not None:
        projector.attach_model_bridges(subject_model, decoder_model)
        calib_texts = list(_CALIBRATION_CORPUS) + [
            f"{r.prompt} {r.ground_truth_english}" for r in train_recs
        ]
        h_src, h_final = collect_tuned_lens_pairs(
            subject_model=subject_model,
            subject_tokenizer=subject_tokenizer,
            texts=calib_texts,
            capture_layer=cfg.capture_layer,
        )
        stage1_metrics = _fit_tuned_lens_stage1(projector, h_src, h_final, cfg)

    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id or 0)
    )
    train_ds = _NeuralesePairDataset(
        train_recs, tensors, tokenizer, use_both_spaces=cfg.use_both_spaces
    )
    val_ds = _NeuralesePairDataset(val_recs, tensors, tokenizer, use_both_spaces=False)

    train_loader: DataLoader[_PairItem] = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=lambda b: _collate_batch(b, pad_token_id=pad_id),
    )
    val_loader: DataLoader[_PairItem] = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=lambda b: _collate_batch(b, pad_token_id=pad_id),
    )

    prefix_ids, suffix_ids = build_translator_prompt_parts(tokenizer)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Evaluate Epoch 0 (pure Stage 1 Tuned-Lens Barycentric Transport) before any Stage 2 SGD
    epoch0_val = _eval_loader(
        decoder_model, projector, prefix_ids, suffix_ids, val_loader, device=device, dtype=dtype
    )
    best_val_loss = epoch0_val
    projector.save_pretrained(out_path)
    history: list[dict[str, float]] = [
        {"epoch": 0, "train_loss": round(epoch0_val, 4), "val_loss": round(epoch0_val, 4)}
    ]
    if log_fn is not None:
        log_fn(history[0])

    tuned_params = (
        list(projector.tuned_norm.parameters())
        + list(projector.tuned_gate.parameters())
        + list(projector.tuned_up.parameters())
        + list(projector.tuned_down.parameters())
    )
    residual_params = (
        list(projector.res_norm.parameters())
        + list(projector.res_up.parameters())
        + list(projector.res_down.parameters())
        + [projector.residual_alpha]
    )
    if not projector._bridge_ready:
        residual_params.extend(
            list(projector.space_embed.parameters()) + list(projector.fallback_linear.parameters())
        )
    all_trainable = tuned_params + residual_params

    optimizer = torch.optim.AdamW(
        [
            {"params": tuned_params, "lr": cfg.tuned_stage2_lr},
            {"params": residual_params, "lr": cfg.residual_lr},
        ],
        weight_decay=cfg.weight_decay,
    )

    total_opt_steps = max(1, (len(train_loader) * cfg.epochs) // max(1, cfg.grad_accum_steps))
    warmup_steps = max(1, int(total_opt_steps * cfg.warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for epoch in range(1, cfg.epochs + 1):
        projector.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        step_count = 0

        for batch_idx, batch in enumerate(train_loader):
            loss = _compute_batch_loss(
                decoder_model, projector, prefix_ids, suffix_ids, batch, device=device, dtype=dtype
            )
            scaled_loss = loss / cfg.grad_accum_steps
            scaled_loss.backward()
            running_loss += float(loss.item())
            step_count += 1

            is_step = ((batch_idx + 1) % cfg.grad_accum_steps == 0) or (
                batch_idx + 1 == len(train_loader)
            )
            if is_step:
                torch.nn.utils.clip_grad_norm_(all_trainable, cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(step_count, 1)
        val_loss = _eval_loader(
            decoder_model, projector, prefix_ids, suffix_ids, val_loader, device=device, dtype=dtype
        )

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
        }
        history.append(epoch_stats)
        if log_fn is not None:
            log_fn(epoch_stats)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            projector.save_pretrained(out_path)

    best_projector = NeuraleseProjector.from_pretrained(out_path, device=str(device), dtype=dtype)
    if subject_model is not None:
        best_projector.attach_model_bridges(subject_model, decoder_model)

    summary = {
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "stage1_alignment": stage1_metrics,
        "best_val_loss": round(best_val_loss, 4),
        "history": history,
        "checkpoint_dir": str(out_path),
    }
    (out_path / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return best_projector, decoder_model, summary
