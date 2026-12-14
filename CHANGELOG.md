# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-14

### Added
- Neuralese wire protocol (`NeuralesePacket`, `NeuraleseMetadata`) with SafeTensors + JSON persistence.
- `LatentThoughtEngine` (Soft-Thinking / COCONUT-style continuous latent reasoning) and `AgentHandoffEngine` (Agent A -> continuous wire embeddings -> Agent B) on `Qwen/Qwen3-8B`.
- Three complementary Neuralese-to-English translators: `LogitLensTranslator`, `PatchscopesTranslator`, and trained `NeuraleseProjector` + LoRA on `Qwen/Qwen3-14B`.
- Topic-disjoint dataset generator (`data/generated`) and BF16 projector + LoRA training pipeline.
- Microsoft Dec 8, 2026 *"AI Safety Can't Wait"* `OversightMonitor` and behavioral faithfulness evaluation benchmark.
- Typer + Rich CLI (`neuralese`), FastAPI server, parameterized SSH/rsync `RemoteRunner`, dev tools (`justfile`, `scripts/doctor.py`, `scripts/inspect_packet.py`, `scripts/bump_version.py`), CI, and GitHub Releases workflow.
