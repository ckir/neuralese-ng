set shell := ["bash", "-euo", "pipefail", "-c"]

py := ".venv/bin/python"
ruff := ".venv/bin/ruff"
mypy := ".venv/bin/mypy"
pytest := ".venv/bin/pytest"
neuralese := ".venv/bin/neuralese"

# Show available recipes
default:
    @just --list

# Run unit tests
test:
    {{pytest}} -q

# Run ruff linter
lint:
    {{ruff}} check src tests scripts

# Auto-format code with ruff
fmt:
    {{ruff}} format src tests scripts
    {{ruff}} check --fix src tests scripts

# Verify formatting without modifying files
fmt-check:
    {{ruff}} format --check src tests scripts

# Run mypy static type checker
typecheck:
    {{mypy}} src/neuralese scripts

# Run full local quality gate (lint + fmt-check + typecheck + test)
check: lint fmt-check typecheck test

# Run local & remote environment healthcheck (--local-only for offline check)
doctor *args:
    {{py}} scripts/doctor.py {{args}}

# Inspect a saved NeuralesePacket (.safetensors or prefix)
inspect packet:
    {{py}} scripts/inspect_packet.py {{packet}}

# Build sdist, wheel, and SHA256SUMS into dist/
build:
    rm -rf dist
    uv build
    cd dist && sha256sum *.whl *.tar.gz > SHA256SUMS.txt
    ls -lh dist

# Bump version (patch | minor | major | X.Y.Z)
bump level:
    {{py}} scripts/bump_version.py {{level}}

# Verify checks, build artifacts, and create annotated tag v<version>
release version:
    @if [[ -n "$(git status --porcelain)" ]]; then echo "Working tree must be clean before tagging."; exit 1; fi
    {{py}} scripts/bump_version.py {{version}}
    git add pyproject.toml src/neuralese/__init__.py
    git commit -m "chore(release): prepare v{{version}}"
    just check
    just build
    git tag -a "v{{version}}" -m "Release v{{version}}"
    @echo "Created tag v{{version}}. Push with: git push origin main --follow-tags"

# Check remote vast.ai GPU box status
gpu-status:
    {{neuralese}} remote status

# Sync local repository to remote vast.ai GPU box
gpu-sync:
    {{neuralese}} remote sync .

# Run pytest on remote vast.ai GPU box
gpu-test: gpu-sync
    {{neuralese}} remote run "pytest -q"

# Train NeuraleseProjector + LoRA on remote vast.ai GPU box
gpu-train num_samples="600" epochs="4" out="checkpoints/default": gpu-sync
    {{neuralese}} remote run "neuralese train --num-samples {{num_samples}} --epochs {{epochs}} --out {{out}}"

# Evaluate held-out test split and pull report locally
gpu-eval checkpoint="checkpoints/default" report="reports/benchmark_report.md":
    {{neuralese}} remote run "neuralese eval --checkpoint {{checkpoint}} --report {{report}}"
    {{neuralese}} remote pull {{report}} {{report}}

# Run live benign + covert-risk neuralese demo on remote GPU box
gpu-demo checkpoint="checkpoints/default":
    {{neuralese}} remote run "neuralese demo --checkpoint {{checkpoint}}"

# Open SSH tunnel for FastAPI service (default port 10100)
gpu-tunnel port="10100":
    ssh -i ~/.ssh/neuralese_vast_ed25519 -N -L {{port}}:127.0.0.1:{{port}} -p 27424 root@69.67.154.148
