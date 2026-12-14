"""Unit tests for developer tooling scripts (inspect_packet and doctor)."""

from __future__ import annotations

from pathlib import Path

import torch
from typer.testing import CliRunner

from neuralese.config import RemoteConfig
from neuralese.protocol import NeuraleseMetadata, NeuralesePacket, save_packet
from scripts.bump_version import bump_version_files, compute_next_version
from scripts.doctor import app as doctor_app
from scripts.doctor import run_local_checks
from scripts.inspect_packet import analyze_packet
from scripts.inspect_packet import app as inspect_app

runner = CliRunner()


def test_analyze_packet_detects_normal_and_collapsed(tmp_path: Path) -> None:
    meta = NeuraleseMetadata(
        source_model="Qwen/Qwen3-8B",
        mode="latent_thought",
        space="hidden_layer",
        layer_index=27,
        num_steps=4,
        hidden_dim=8,
    )
    diverse = NeuralesePacket(vectors=torch.randn(4, 8), metadata=meta)
    rep_diverse = analyze_packet(diverse)
    assert rep_diverse["vectors"]["shape"] == [4, 8]
    assert rep_diverse["vectors"]["collapsed_warning"] is False

    base = torch.ones(1, 8)
    collapsed_pkt = NeuralesePacket(vectors=base.repeat(4, 1), metadata=meta)
    rep_collapsed = analyze_packet(collapsed_pkt)
    assert rep_collapsed["vectors"]["collapsed_warning"] is True
    assert rep_collapsed["vectors"]["mean_adjacent_cosine"] > 0.999

    pkt_path, _ = save_packet(diverse, tmp_path / "diag")
    res = runner.invoke(inspect_app, [str(pkt_path)])
    assert res.exit_code == 0
    assert "Neuralese Packet Summary" in res.stdout


def test_doctor_local_checks(tmp_path: Path) -> None:
    fake_key = tmp_path / "test_key"
    fake_key.write_text("dummy", encoding="utf-8")
    fake_key.chmod(0o600)

    checks = run_local_checks(RemoteConfig(ssh_key=str(fake_key)))
    by_name = {c["check"]: c for c in checks}
    assert by_name["Python >= 3.12"]["ok"] is True
    assert by_name["SSH private key"]["ok"] is True

    res = runner.invoke(
        doctor_app,
        ["--local-only"],
        env={"NEURALESE_REMOTE_SSH_KEY": str(fake_key)},
    )
    assert res.exit_code == 0
    assert "PyTorch importable" in res.stdout


def test_bump_version_files(tmp_path: Path) -> None:
    assert compute_next_version("0.1.0", "patch") == "0.1.1"
    assert compute_next_version("0.1.0", "minor") == "0.2.0"
    assert compute_next_version("0.1.0", "major") == "1.0.0"
    assert compute_next_version("0.1.0", "0.3.5") == "0.3.5"

    py = tmp_path / "pyproject.toml"
    py.write_text('[project]\nname = "neuralese-ng"\nversion = "0.1.0"\n', encoding="utf-8")
    init = tmp_path / "__init__.py"
    init.write_text('__version__ = "0.1.0"\n', encoding="utf-8")

    old, new = bump_version_files("minor", pyproject_path=py, init_path=init)
    assert (old, new) == ("0.1.0", "0.2.0")
    assert 'version = "0.2.0"' in py.read_text(encoding="utf-8")
    assert '__version__ = "0.2.0"' in init.read_text(encoding="utf-8")
