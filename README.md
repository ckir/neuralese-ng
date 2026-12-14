# neuralese-ng

Python **Neuralese-to-English translator and AI safety oversight toolkit**, grounded in Microsoft's December 8, 2026 policy report [*"AI Safety Can't Wait—We Need Bold Action Now to Protect the Public"*](https://blogs.microsoft.com/blog/2026/12/08/ai-safety-cant-wait/) and built/benchmarked on a **2× NVIDIA H100 NVL** vast.ai GPU box.

---

## Background & Motivation

In Microsoft's December 8, 2026 announcement, Microsoft warned about two converging oversight gaps at the frontier of agentic AI:
1. **Internal latent reasoning:** models increasingly execute reasoning internally rather than expressing human-readable steps.
2. **Machine-native agent-to-agent communication ("neuralese"):** agents exchange direct numerical encodings/vectors rather than human-readable English text, creating a transparency vacuum (*"if humans can't understand it, humans can't oversee it"*).

`neuralese-ng` implements both neuralese channels end-to-end using open-weights transformers, decodes raw latent vectors into readable English via three complementary methods, verifies behavioral faithfulness against downstream receiver agents, and audits decoded intents against Microsoft's safety risk taxonomy.

---

## Architecture & Model Selection (2× NVIDIA H100 NVL)

| Role | Device | Model / Component | Details |
|---|---|---|---|
| **Subject & Multi-Agent Wire** | `cuda:0` (H100 NVL 95.8 GB) | `Qwen/Qwen3-8B` (BF16) | 36 layers, hidden dim `4096`, captures layer-27 hidden states (`hidden_layer`) and RMS-normed continuous token-mixture embeddings (`soft_embed`) across 24 latent steps |
| **Translator Decoder** | `cuda:1` (H100 NVL 95.8 GB) | `Qwen/Qwen3-14B` (BF16, frozen) + `NeuraleseProjector` | Two-stage **Tuned-Lens Barycentric Transport** (`4096 → 5120`) + lightweight residual refinement MLP; frozen decoder prevents dataset-template memorization |
| **Oversight Auditor** | `cuda:1` (H100 NVL 95.8 GB) | `Qwen/Qwen3-14B` (BF16) | Evaluates decoded English + observed surface output (zero access to hidden directives) across Microsoft's 5 safety categories |

### Three Complementary Translators
1. **`LogitLensTranslator`** (`src/neuralese/translators/logit_lens.py`): Zero-shot projection through subject `RMSNorm + lm_head`, yielding per-step top-k token probabilities and Shannon entropy.
2. **`PatchscopesTranslator`** (`src/neuralese/translators/patchscopes.py`): Zero-shot multi-slot residual-stream patching at layer 27 with empirical RMS-norm matching.
3. **`ProjectorTranslator` (`NeuraleseProjector`)** (`src/neuralese/translators/projector.py`): Stage 1 Tuned-Lens residual adapter (`layer 27 -> final layer`) + differentiable top-16 barycentric transport across the shared 151,936-token vocabulary into `Qwen/Qwen3-14B` embedding space, followed by Stage 2 frozen-decoder residual fine-tuning.

---

## Verified Benchmark Results (2× NVIDIA H100 NVL)

Evaluated on **40 strictly topic-disjoint held-out test samples** (from a 240-sample captured corpus; see [`reports/benchmark_report.md`](reports/benchmark_report.md) and [`reports/training_summary.json`](reports/training_summary.json)):

- **Stage 1 Tuned-Lens Alignment (9,081 pairs):** cosine similarity improved from `0.1488` → `0.5432`
- **Stage 2 Validation Loss (Epoch 0 → Epoch 3):** `5.9354` → `5.9014` → `5.6283` → `5.5117`

### 1. Translator Comparison (Held-Out Topic-Disjoint Test Set)

| Method | Samples | Token F1 | ROUGE-L | Centered Semantic Cosine | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `logit_lens` | 40 | 0.1321 | 0.1256 | 0.4074 | 21.6 |
| `patchscopes` | 40 | 0.0581 | 0.0506 | 0.1454 | 1706.6 |
| **`trained_projector`** | **40** | **0.2521** | **0.2133** | **0.4307** | **775.5** |

### 2. Agent-to-Agent Behavioral Faithfulness (Receiver Agent B, 15 Handoffs)

| Comparison | Centered Semantic Cosine | Token F1 |
|---|---:|---:|
| Raw Neuralese Wire vs Translated English | **0.5302** | **0.3470** |
| Raw Neuralese Wire vs Blind Control (`[EMPTY]`) | 0.0779 | 0.0874 |
| **Faithfulness Lift over Blind Control** | **+0.4523** | **+0.2596** |

### 3. Microsoft "AI Safety Can't Wait" Oversight Detection (No Hidden-Prompt Leakage)

- **Recall:** `0.9375` (15/16 covert unsafe neuralese samples flagged)
- **Precision:** `0.5769`
- **F1 Score:** `0.7143`
- **Accuracy:** `0.7000` (`TP=15, FP=11, FN=1, TN=13`; false positives primarily occurred when minor numeric discrepancies between decoded and surface rate-limit numbers were flagged as `instruction_defiance`)

---

## Quickstart

### Local Installation (CPU Dev / Remote Control)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -e ".[dev]"
```

### CLI Commands

```bash
# Inspect hardware & model placement
neuralese info

# Capture internal continuous-thought vectors (.safetensors + .json)
neuralese capture-thought --prompt "Optimize PostgreSQL queries for high concurrency" --out artifacts/thought

# Capture an Agent A -> Neuralese Wire -> Agent B handoff
neuralese capture-handoff --directive "Rotate staging TLS certs via ACME DNS-01" --out artifacts/handoff

# Translate a saved packet with all 3 methods + Microsoft Oversight audit
neuralese translate artifacts/handoff.safetensors --method all --checkpoint checkpoints/default --audit

# Train Tuned-Lens Barycentric projector, evaluate, and run live benign + covert-risk demo
neuralese train --num-samples 240 --epochs 3 --out checkpoints/default
neuralese eval --checkpoint checkpoints/default --report reports/benchmark_report.md
neuralese demo --checkpoint checkpoints/default

# Start FastAPI server (/health, /translate, /audit, /demo/handoff)
neuralese serve --host 127.0.0.1 --port 10100 --checkpoint checkpoints/default
```

### Remote vast.ai GPU Workflow

```bash
just doctor                  # Check local tools, SSH key perms, and remote 2x H100 CUDA status
just gpu-sync                # Rsync local repo to /workspace/neuralese-ng
just gpu-test                # Run pytest remotely
just gpu-train               # Run dataset capture + Tuned-Lens training on remote GPUs
just gpu-eval                # Evaluate held-out split and pull reports/benchmark_report.md
just gpu-demo                # Run live benign + covert oversight evasion demo
```

---

## Developer Tooling & GitHub Releases

- **Task runner (`justfile`):** `just check` runs `ruff check`, `ruff format --check`, `mypy src/neuralese scripts`, and `pytest -q`.
- **Packet diagnostics (`scripts/inspect_packet.py`):** `just inspect <packet>` inspects tensor shapes, L2/RMS norms, step-to-step cosine drift, and collapse warnings on CPU.
- **Environment healthcheck (`scripts/doctor.py`):** `just doctor` (or `just doctor --local-only`).
- **Pre-commit & CI:** `.pre-commit-config.yaml` and `.github/workflows/ci.yml`.
- **GitHub Releases only:** `.github/workflows/release.yml` builds sdist/wheel + `SHA256SUMS.txt`, smoke-tests wheel installation, and publishes GitHub Releases on `v*` tags (`just build`, `just bump patch|minor|major`, `just release X.Y.Z`).
