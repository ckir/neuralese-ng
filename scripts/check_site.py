"""Verify integrity and benchmark parity for the static site in site/."""

from __future__ import annotations

import argparse
import sys
from html.parser import HTMLParser
from pathlib import Path

REQUIRED_FILES: tuple[str, ...] = (
    "index.html",
    "style.css",
    "script.js",
    "assets/banner.webp",
    "assets/og.jpg",
    "assets/profile.png",
)

BENCHMARK_METRICS: tuple[str, ...] = (
    "0.2521",
    "0.4307",
    "+0.4523",
    "0.9375",
)


class _SiteHTMLParser(HTMLParser):
    """Collect local links, copy buttons, command codes, and status live regions."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.local_refs: list[str] = []
        self.copy_buttons: list[tuple[str, str]] = []
        self.install_cmds: list[str] = []
        self.copy_status_nodes: list[str | None] = []

        self._in_install = False
        self._install_depth = 0
        self._in_cmd_code = False
        self._cmd_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if attr_map.get("id") == "install":
            self._in_install = True
            self._install_depth = 1
        elif self._in_install:
            self._install_depth += 1

        if attr_map.get("id") == "copy-status":
            self.copy_status_nodes.append(attr_map.get("role"))

        for key in ("href", "src"):
            val = attr_map.get(key)
            if val is not None and val.startswith("./"):
                self.local_refs.append(val)

        if self._in_install and tag == "code" and "data-cmd" in attr_map:
            self._in_cmd_code = True
            self._cmd_chunks = []

        if tag == "button" and "data-copy" in attr_map:
            self.copy_buttons.append(
                (attr_map.get("data-copy") or "", attr_map.get("aria-label") or "")
            )

    def handle_data(self, data: str) -> None:
        if self._in_cmd_code:
            self._cmd_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._in_cmd_code and tag == "code":
            self.install_cmds.append("".join(self._cmd_chunks).strip())
            self._in_cmd_code = False
            self._cmd_chunks = []

        if self._in_install:
            self._install_depth -= 1
            if self._install_depth <= 0:
                self._in_install = False
                self._install_depth = 0


def validate_site(site_dir: Path, report_path: Path) -> list[str]:
    """Return a list of validation errors; empty list means all checks passed."""
    errors: list[str] = []

    for rel in REQUIRED_FILES:
        target = site_dir / rel
        if not target.is_file():
            errors.append(f"Missing required site file: {target}")
        elif target.stat().st_size == 0:
            errors.append(f"Empty required site file: {target}")

    index_path = site_dir / "index.html"
    if not index_path.is_file():
        return errors

    html_text = index_path.read_text(encoding="utf-8")
    parser = _SiteHTMLParser()
    parser.feed(html_text)
    parser.close()

    for ref in parser.local_refs:
        clean_ref = ref.split("#", 1)[0].split("?", 1)[0]
        rel_path = "index.html" if clean_ref in ("./", ".") else clean_ref.removeprefix("./")
        resolved = (site_dir / rel_path).resolve()
        try:
            resolved.relative_to(site_dir.resolve())
        except ValueError:
            errors.append(f"Relative reference escapes site directory: {ref}")
            continue
        if not resolved.exists():
            errors.append(f"Broken relative reference in index.html: {ref} -> {resolved}")

    if len(parser.copy_status_nodes) != 1:
        errors.append(
            f"Expected exactly one id='copy-status' element, found {len(parser.copy_status_nodes)}"
        )
    elif parser.copy_status_nodes[0] != "status":
        errors.append(
            f"Expected id='copy-status' to have role='status', got {parser.copy_status_nodes[0]!r}"
        )

    if not parser.copy_buttons:
        errors.append("Expected at least one <button data-copy='...'> in #install")

    seen_labels: set[str] = set()
    cmd_set = set(parser.install_cmds)
    for data_copy, aria_label in parser.copy_buttons:
        if not aria_label.startswith("Copy"):
            errors.append(f"Copy button aria-label must start with 'Copy', got {aria_label!r}")
        if aria_label in seen_labels:
            errors.append(f"Duplicate copy button aria-label: {aria_label!r}")
        seen_labels.add(aria_label)

        if data_copy not in cmd_set:
            errors.append(
                f"Copy button data-copy does not match any <code data-cmd> in #install: {data_copy!r}"
            )

    if not report_path.is_file():
        errors.append(f"Missing benchmark report: {report_path}")
    else:
        report_text = report_path.read_text(encoding="utf-8")
        for metric in BENCHMARK_METRICS:
            if metric not in report_text:
                errors.append(f"Metric {metric!r} not found in {report_path}")
            if metric not in html_text:
                errors.append(f"Metric {metric!r} missing from {index_path}")

    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for validating the static site."""
    parser = argparse.ArgumentParser(description="Validate neuralese-ng static GitHub Pages site.")
    parser.add_argument("--site", type=Path, default=Path("site"), help="Path to site directory.")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/benchmark_report.md"),
        help="Path to benchmark_report.md for metric parity check.",
    )
    args = parser.parse_args(argv)

    errors = validate_site(args.site, args.report)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"OK: {args.site} passed all checks "
        f"({len(REQUIRED_FILES)} files, metric parity with {args.report})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
