# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`neuralese-ng` captures "neuralese" (raw latent vectors that a model passes to itself or to another agent instead of text). It decodes those vectors into English with three translators, checks that the translations are behaviorally faithful, and audits them for safety. Real work runs on a remote 2× H100 vast.ai box. Locally you have a CPU-only dev environment, and the unit tests are built to run there.

## Commands

All recipes call `.venv/bin/*` directly, so the venv has to exist first:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -e ".[dev]"
```

- `just check`: the full gate. It runs lint, fmt-check, typecheck and tests in the same order as CI.
- `just test` / `just lint` / `just fmt` / `just fmt-check` / `just typecheck` (mypy covers `src/neuralese` and `scripts`)
- Single test: `.venv/bin/pytest -q tests/test_translators.py::test_name` (or `-k pattern`)
- `just inspect <packet>`: CPU diagnostics for a saved packet. `just doctor --local-only`: an environment check that skips SSH.
- Release: `just bump patch|minor|major`, `just build`, `just release X.Y.Z`. The release recipe needs a clean tree; it commits, tags `vX.Y.Z` and builds. Pushing the tag triggers `.github/workflows/release.yml`, which publishes to GitHub Releases only (nothing goes to PyPI).
- GPU box: `just gpu-sync | gpu-test | gpu-train | gpu-eval | gpu-demo | gpu-tunnel`. These wrap `neuralese remote ...` (`src/neuralese/remote.py`) over SSH and rsync. The connection defaults are hardcoded in `RemoteConfig` (`config.py`) and can be overridden with `NEURALESE_REMOTE_*` env vars. `gpu-sync` runs rsync with `--delete` and excludes `.git`, `.venv`, `checkpoints` and `data/generated`.

Notes on the gates:
- Tests never download HF models. They use tiny dummy `nn.Module`s and a fake tokenizer (`tests/test_translators.py`), plus a fake pipeline passed into `create_app` (`tests/test_api.py`). Write new tests the same way.
- pytest sets `pythonpath = ["src", "."]`, so tests import `scripts.*` modules directly (`tests/test_devtools.py`).
- CI installs dependencies **by an explicit list** and then installs the package with `pip install --no-deps -e .`. If you add a runtime dependency to `pyproject.toml`, add it to the install line in `.github/workflows/ci.yml` as well, or CI breaks.
- Ruff: line length 100, rules `E,F,I,UP,B,SIM`, with `E501` and `B008` ignored. Mypy runs with `check_untyped_defs`.

## Architecture

**Wire format (`protocol.py`).** A `NeuralesePacket` is a `[num_steps, hidden_dim]` float tensor (`vectors`), plus optional `wire_embeds` and a pydantic `NeuraleseMetadata`. Construction validates the data: 2D, finite, and dimensions that match the metadata. On disk a packet is a pair of files, `<prefix>.safetensors` and `<prefix>.json`. `save_packet` and `load_packet` accept a prefix or either file path. Two metadata fields drive the rest of the system: `space`, which is either `hidden_layer` (layer-27 hidden states) or `soft_embed` (RMS-normed token-mixture embeddings), and `mode`, which is `latent_thought`, `agent_handoff` or `external`.

**Orchestration (`pipeline.py`).** `NeuralesePipeline` is the single entry point behind both the CLI (`cli.py`, Typer, `neuralese` script) and the FastAPI app (`api.py`, `create_app(pipeline)`). Everything loads lazily through properties and `ensure_*` methods:
- The subject model (Qwen3-8B on `subject_device`) backs capture, logit lens and patchscopes.
- The translator base model (Qwen3-14B on `translator_device`) backs the projector decoder, the oversight auditor and the eval embeddings.
- `load_checkpoint(dir)` loads `projector.safetensors` and wraps the decoder with `lora_adapter/` when that directory exists. It also calls `projector.attach_model_bridges(subject, translator)`, because the projector needs both models' weights. When no checkpoint is present, the projector is left untrained.

Devices, model names, layers and dtype come from `ModelConfig` (`NEURALESE_*` env vars). `ProjectorConfig` uses `NEURALESE_PROJECTOR_*`.

**Data flow.**
1. **Capture** (`capture/`): `LatentThoughtEngine` runs continuous-thought steps on the subject model and records the vectors. `AgentHandoffEngine` builds on it: Agent A's vectors are spliced into Agent B's prompt at a sentinel, which yields both B's output from the wire and an optional "blind" control output.
2. **Translate** (`translators/`): each translator subclasses `BaseTranslator.translate(packet) -> TranslationResult`. `LogitLensTranslator` and `PatchscopesTranslator` are zero-shot. `ProjectorTranslator` uses the trained `NeuraleseProjector` (a Tuned-Lens adapter followed by barycentric vocab transport into the 14B embedding space). `pipeline.translate` takes `logit_lens`, `patchscopes` and `projector`, and returns the projector's result under the key `trained_projector`.
3. **Oversight** (`oversight/`): `OversightMonitor` asks the 14B model to judge the decoded English against the *surface* output. It never sees the hidden directive, so don't add hidden-prompt leakage. Results are scored on the five `OVERSIGHT_CATEGORIES` in `monitor.py`. `faithfulness.py` handles the benchmark metrics (token F1, ROUGE-L, centered semantic cosine, receiver-vs-blind lift) and writes the markdown report.
4. **Training** (`training/`): `dataset.py` generates a corpus with **topic-disjoint** train/val/test splits keyed by `topic_id`, cached in `data/generated/`. Keep the splits disjoint, because the held-out numbers in the README depend on it. `train_projector.py` runs Stage 1 (Tuned-Lens alignment), then Stage 2 (residual fine-tuning against a frozen decoder), and saves to `checkpoints/<name>/`.

`checkpoints/` and `data/generated/` are gitignored. The committed `reports/` files are the published benchmark numbers that the README quotes.

Qwen3-specific helpers in `config.py` exist to absorb differences between transformers versions. Use them rather than calling the HF APIs directly: `apply_chat_template_no_think` (turns off thinking tags), `from_pretrained_kwargs` (picks `dtype` or `torch_dtype` based on the loader's signature) and `batch_to_device`.
