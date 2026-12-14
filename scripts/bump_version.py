"""Atomic version bumper for pyproject.toml and src/neuralese/__init__.py."""

from __future__ import annotations

import re
from pathlib import Path

import typer

app = typer.Typer(
    add_completion=False, help="Bump semantic version in pyproject.toml and __init__.py."
)

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
_PYPROJECT_VER_RE = re.compile(r'^(version\s*=\s*")([^"]+)(")', re.MULTILINE)
_INIT_VER_RE = re.compile(r'^(__version__\s*=\s*")([^"]+)(")', re.MULTILINE)


def compute_next_version(current: str, target: str) -> str:
    """Compute next semantic version from `current` given `patch|minor|major` or `X.Y.Z`.

    Args:
        current: Current version string (e.g., "1.2.3").
        target: Bump target - "patch", "minor", "major", or a specific version.

    Returns:
        The computed next version string.

    Raises:
        ValueError: If current is not valid semver or target is invalid.

    Example:
        >>> compute_next_version("1.2.3", "patch")
        '1.2.4'
        >>> compute_next_version("1.2.3", "minor")
        '1.3.0'
    """
    cur_match = _SEMVER_RE.match(current.strip())
    if not cur_match:
        raise ValueError(f"Current version is not X.Y.Z semver: {current!r}")
    major, minor, patch = (int(x) for x in cur_match.groups())

    norm = target.strip().lower()
    if norm == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if norm == "minor":
        return f"{major}.{minor + 1}.0"
    if norm == "major":
        return f"{major + 1}.0.0"

    if _SEMVER_RE.match(target.strip()):
        return target.strip()
    raise ValueError(f"Invalid bump target {target!r}: expected patch|minor|major or X.Y.Z")


def bump_version_files(
    target: str,
    pyproject_path: Path = Path("pyproject.toml"),
    init_path: Path = Path("src/neuralese/__init__.py"),
) -> tuple[str, str]:
    """Update version strings in `pyproject.toml` and `src/neuralese/__init__.py`.

    Atomically updates version references in both files.

    Args:
        target: Bump target - "patch", "minor", "major", or a specific version.
        pyproject_path: Path to pyproject.toml (default: "pyproject.toml").
        init_path: Path to __init__.py (default: "src/neuralese/__init__.py").

    Returns:
        Tuple of (old_version, new_version).

    Raises:
        ValueError: If version patterns are not found in either file.

    Example:
        >>> old, new = bump_version_files("patch")
        >>> print(f"{old} -> {new}")
        0.1.0 -> 0.1.1
    """
    py_text = pyproject_path.read_text(encoding="utf-8")
    init_text = init_path.read_text(encoding="utf-8")

    py_match = _PYPROJECT_VER_RE.search(py_text)
    if not py_match:
        raise ValueError(f'Could not find `version = "..."` in {pyproject_path}')
    current = py_match.group(2)
    next_ver = compute_next_version(current, target)

    new_py = _PYPROJECT_VER_RE.sub(rf"\g<1>{next_ver}\g<3>", py_text, count=1)
    if not _INIT_VER_RE.search(init_text):
        raise ValueError(f'Could not find `__version__ = "..."` in {init_path}')
    new_init = _INIT_VER_RE.sub(rf"\g<1>{next_ver}\g<3>", init_text, count=1)

    pyproject_path.write_text(new_py, encoding="utf-8")
    init_path.write_text(new_init, encoding="utf-8")
    return current, next_ver


@app.command()
def main(
    target: str = typer.Argument(..., help="patch | minor | major | X.Y.Z"),
    pyproject: Path = typer.Option(Path("pyproject.toml"), "--pyproject"),
    init_file: Path = typer.Option(Path("src/neuralese/__init__.py"), "--init-file"),
) -> None:
    """Bump version in pyproject.toml and src/neuralese/__init__.py.

    Args:
        target: Bump target - "patch", "minor", "major", or a specific X.Y.Z version.
        pyproject: Path to pyproject.toml file.
        init_file: Path to __init__.py file.

    Example:
        > python scripts/bump_version.py patch
        Bumped version: 0.1.0 -> 0.1.1
    """
    old, new = bump_version_files(target, pyproject_path=pyproject, init_path=init_file)
    typer.echo(f"Bumped version: {old} -> {new}")


if __name__ == "__main__":
    app()
