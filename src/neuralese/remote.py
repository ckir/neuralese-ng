"""Parameterized SSH/rsync runner for managing the remote vast.ai GPU box."""

from __future__ import annotations

import subprocess
from pathlib import Path

from neuralese.config import RemoteConfig


class RemoteRunner:
    """Safely syncs code, runs remote commands, and pulls reports over SSH/rsync."""

    def __init__(self, config: RemoteConfig | None = None) -> None:
        self.config = config or RemoteConfig()

    @property
    def ssh_key_path(self) -> str:
        return str(Path(self.config.ssh_key).expanduser())

    @property
    def ssh_target(self) -> str:
        return f"{self.config.user}@{self.config.host}"

    def build_ssh_base(self) -> list[str]:
        return [
            "ssh",
            "-i",
            self.ssh_key_path,
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-p",
            str(self.config.port),
            self.ssh_target,
        ]

    def build_rsync_ssh_transport(self) -> str:
        return (
            f"ssh -i {self.ssh_key_path} -o StrictHostKeyChecking=accept-new -p {self.config.port}"
        )

    def build_sync_args(self, local_dir: str | Path) -> list[str]:
        src = str(Path(local_dir).resolve()).rstrip("/") + "/"
        dst = f"{self.ssh_target}:{self.config.remote_dir.rstrip('/')}/"
        return [
            "rsync",
            "-az",
            "--delete",
            "--exclude",
            ".git",
            "--exclude",
            ".venv",
            "--exclude",
            "__pycache__",
            "--exclude",
            ".pytest_cache",
            "--exclude",
            "checkpoints",
            "--exclude",
            "data/generated",
            "-e",
            self.build_rsync_ssh_transport(),
            src,
            dst,
        ]

    def build_pull_args(self, remote_rel_path: str, local_dst: str | Path) -> list[str]:
        remote_path = f"{self.config.remote_dir.rstrip('/')}/{remote_rel_path.lstrip('/')}"
        return [
            "rsync",
            "-az",
            "-e",
            self.build_rsync_ssh_transport(),
            f"{self.ssh_target}:{remote_path}",
            str(local_dst),
        ]

    def sync(self, local_dir: str | Path = ".") -> subprocess.CompletedProcess[str]:
        mkdir_cmd = self.build_ssh_base() + [f"mkdir -p {self.config.remote_dir}"]
        subprocess.run(mkdir_cmd, check=True, text=True)
        return subprocess.run(self.build_sync_args(local_dir), check=True, text=True)

    def pull(self, remote_rel_path: str, local_dst: str | Path) -> subprocess.CompletedProcess[str]:
        Path(local_dst).parent.mkdir(parents=True, exist_ok=True)
        return subprocess.run(
            self.build_pull_args(remote_rel_path, local_dst), check=True, text=True
        )

    def exec(self, command: str, activate_venv: bool = True) -> subprocess.CompletedProcess[str]:
        if activate_venv:
            wrapped = (
                f"source {self.config.remote_venv}/bin/activate && "
                f"cd {self.config.remote_dir} && {command}"
            )
        else:
            wrapped = command
        return subprocess.run(self.build_ssh_base() + [wrapped], check=True, text=True)

    def status(self) -> subprocess.CompletedProcess[str]:
        return self.exec("nvidia-smi && python --version", activate_venv=True)
