"""Unit tests for Typer CLI commands and RemoteRunner argument construction."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from neuralese.cli import app
from neuralese.config import RemoteConfig
from neuralese.remote import RemoteRunner

runner = CliRunner()


def test_cli_info_command() -> None:
    res = runner.invoke(app, ["info"])
    assert res.exit_code == 0
    assert "Qwen/Qwen3-8B" in res.stdout
    assert "Qwen/Qwen3-14B" in res.stdout


def test_remote_runner_builds_safe_ssh_and_rsync_args(tmp_path: Path) -> None:
    cfg = RemoteConfig(
        host="69.67.154.148",
        port=27424,
        user="root",
        ssh_key="~/.ssh/neuralese_vast_ed25519",
        remote_dir="/workspace/neuralese-ng",
    )
    rr = RemoteRunner(cfg)

    ssh_cmd = rr.build_ssh_base()
    assert ssh_cmd[:2] == ["ssh", "-i"]
    assert "27424" in ssh_cmd
    assert "root@69.67.154.148" in ssh_cmd

    rsync_cmd = rr.build_sync_args(tmp_path)
    assert rsync_cmd[0] == "rsync"
    assert "--delete" in rsync_cmd
    assert "root@69.67.154.148:/workspace/neuralese-ng/" in rsync_cmd
