"""Local and remote vast.ai GPU environment healthcheck."""

from __future__ import annotations

import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import typer
from rich.console import Console
from rich.table import Table

from neuralese.config import RemoteConfig
from neuralese.remote import RemoteRunner

app = typer.Typer(add_completion=False, help="Check local dev tools and remote vast.ai GPU box.")
console = Console()


def run_local_checks(rcfg: RemoteConfig | None = None) -> list[dict[str, Any]]:
    """Run deterministic local environment and SSH key permission checks."""
    cfg = rcfg or RemoteConfig()
    checks: list[dict[str, Any]] = []

    py_ok = sys.version_info >= (3, 12)
    checks.append(
        {
            "check": "Python >= 3.12",
            "ok": py_ok,
            "detail": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        }
    )

    for tool in ("ruff", "mypy", "pytest"):
        found = shutil.which(tool) or (Path(sys.executable).parent / tool)
        exists = isinstance(found, str) or (isinstance(found, Path) and found.exists())
        checks.append(
            {
                "check": f"Dev tool: {tool}",
                "ok": exists,
                "detail": str(found) if exists else "not found",
            }
        )

    checks.append(
        {
            "check": "PyTorch importable",
            "ok": True,
            "detail": f"torch {torch.__version__} (local cuda={torch.cuda.is_available()})",
        }
    )

    key_path = Path(cfg.ssh_key).expanduser()
    if key_path.exists():
        mode = stat.S_IMODE(key_path.stat().st_mode)
        perm_ok = (mode & 0o077) == 0
        checks.append(
            {
                "check": "SSH private key",
                "ok": perm_ok,
                "detail": f"{key_path} (mode={oct(mode)})",
            }
        )
    else:
        checks.append(
            {
                "check": "SSH private key",
                "ok": False,
                "detail": f"missing at {key_path}",
            }
        )

    return checks


def run_remote_checks(rcfg: RemoteConfig | None = None) -> list[dict[str, Any]]:
    """Probe the remote vast.ai instance over SSH."""
    rr = RemoteRunner(rcfg)
    checks: list[dict[str, Any]] = []
    probe_cmd = (
        "python -c 'import torch, transformers, peft, neuralese; "
        "print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())' && "
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
    )
    try:
        proc = subprocess.run(
            rr.build_ssh_base()
            + [
                f"source {rr.config.remote_venv}/bin/activate && cd {rr.config.remote_dir} && {probe_cmd}"
            ],
            capture_output=True,
            text=True,
            timeout=25,
            check=True,
        )
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        checks.append(
            {
                "check": "Remote vast.ai SSH & CUDA",
                "ok": True,
                "detail": " | ".join(lines[-3:]),
            }
        )
    except Exception as exc:
        checks.append(
            {
                "check": "Remote vast.ai SSH & CUDA",
                "ok": False,
                "detail": str(exc),
            }
        )
    return checks


@app.command()
def main(
    local_only: bool = typer.Option(False, "--local-only", help="Skip remote vast.ai SSH check."),
) -> None:
    """Verify local tooling and (optionally) remote vast.ai GPU box readiness."""
    cfg = RemoteConfig()
    results = run_local_checks(cfg)
    if not local_only:
        results.extend(run_remote_checks(cfg))

    table = Table(title="neuralese-ng Doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details", style="white")
    all_ok = True
    for row in results:
        status = "[green]PASS[/green]" if row["ok"] else "[red]FAIL[/red]"
        if not row["ok"]:
            all_ok = False
        table.add_row(row["check"], status, row["detail"])
    console.print(table)
    if not all_ok:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
