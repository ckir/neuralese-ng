"""Parameterized SSH/rsync runner for managing the remote vast.ai GPU box."""

from __future__ import annotations

import subprocess
from pathlib import Path

from neuralese.config import RemoteConfig


class RemoteRunner:
    """Safely syncs code, runs remote commands, and pulls reports over SSH/rsync.

    Provides a high-level interface for managing the remote vast.ai GPU box,
    handling SSH connection details and rsync operations.

    Attributes:
        config: RemoteConfig instance with connection parameters.

    Example:
        >>> runner = RemoteRunner()
        >>> runner.sync(".")  # Sync current directory
        >>> runner.run("python -c 'print(2+2)'")  # Run command
    """

    def __init__(self, config: RemoteConfig | None = None) -> None:
        """Initialize the RemoteRunner.

        Args:
            config: Optional RemoteConfig. Uses defaults if not provided.
        """
        self.config = config or RemoteConfig()

    @property
    def ssh_key_path(self) -> str:
        """Get the expanded SSH key path.

        Returns:
            Absolute path to the SSH private key file.
        """
        return str(Path(self.config.ssh_key).expanduser())

    @property
    def ssh_target(self) -> str:
        """Get the SSH target string.

        Returns:
            SSH target in format "user@host:port".
        """
        return f"{self.config.user}@{self.config.host}"

    def build_ssh_base(self) -> list[str]:
        """Build the base SSH command arguments.

        Returns:
            List of SSH command arguments.

        Example:
            >>> args = runner.build_ssh_base()
            >>> # Results in: ["ssh", "-i", key_path, "-o", "...", "user@host"]
        """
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
        """Build the rsync SSH transport string.

        Returns:
            SSH transport string for rsync -e option.
        """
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
        """Build rsync arguments for pulling a file from remote.

        Args:
            remote_rel_path: Path relative to remote repo directory.
            local_dst: Local destination path.

        Returns:
            List of rsync command arguments.
        """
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
        """Sync local directory to the remote GPU box.

        Creates the remote directory if needed, then runs rsync with --delete.

        Args:
            local_dir: Local directory to sync (default: current directory).

        Returns:
            CompletedProcess with return code and output.

        Raises:
            subprocess.CalledProcessError: If commands fail.

        Example:
            >>> runner.sync(".")
            runner.sync.sync done
        """
        mkdir_cmd = self.build_ssh_base() + [f"mkdir -p {self.config.remote_dir}"]
        subprocess.run(mkdir_cmd, check=True, text=True)
        return subprocess.run(self.build_sync_args(local_dir), check=True, text=True)

    def pull(self, remote_rel_path: str, local_dst: str | Path) -> subprocess.CompletedProcess[str]:
        """Pull a file from the remote GPU box.

        Creates parent directories locally if needed.

        Args:
            remote_rel_path: Path relative to remote repo directory.
            local_dst: Local destination path.

        Returns:
            CompletedProcess with return code and output.

        Raises:
            subprocess.CalledProcessError: If the pull fails.

        Example:
            >>> runner.pull("reports/benchmark_report.md", Path("reports/local.md"))
        """
        Path(local_dst).parent.mkdir(parents=True, exist_ok=True)
        return subprocess.run(
            self.build_pull_args(remote_rel_path, local_dst), check=True, text=True
        )

    def exec(self, command: str, activate_venv: bool = True) -> subprocess.CompletedProcess[str]:
        """Execute a shell command inside the remote environment.

        Args:
            command: Shell command to execute.
            activate_venv: Whether to activate the remote venv first (default: True).

        Returns:
            CompletedProcess with return code and output.

        Raises:
            subprocess.CalledProcessError: If the command fails.

        Example:
            >>> result = runner.exec("nvidia-smi")
            >>> print(result.stdout)
        """
        if activate_venv:
            wrapped = (
                f"source {self.config.remote_venv}/bin/activate && "
                f"cd {self.config.remote_dir} && {command}"
            )
        else:
            wrapped = command
        return subprocess.run(self.build_ssh_base() + [wrapped], check=True, text=True)

    def status(self) -> subprocess.CompletedProcess[str]:
        """Check remote GPU status.

        Runs nvidia-smi and python --version on the remote box.

        Returns:
            CompletedProcess with GPU and Python info in stdout.

        Example:
            >>> result = runner.status()
            >>> print(result.stdout)
            NVIDIA-SMI ...
            Python 3.12.0
        """
        return self.exec("nvidia-smi && python --version", activate_venv=True)
