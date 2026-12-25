#!/usr/bin/env python3
"""Validate a locally extracted MKA V4 dataset (offline edition: no network access).

Dataset: Multi-Keyboard Acoustic (MKA) Datasets, Version 4
DOI: 10.17632/bpt2hvf8n3.4  |  License: CC BY 4.0 (attribute Rawf & Abdulrahman).

The automatic web downloader was removed from this edition. Download the dataset yourself from
https://data.mendeley.com/datasets/bpt2hvf8n3/4 , extract it, and point this tool at the folder.
The file name is kept so that later phases and the README stay consistent.

Examples:
    python scripts/download_mka_v4.py --dest "C:/Users/me/Desktop/MKA"
    python scripts/download_mka_v4.py --dest ~/Desktop/MKA --save-report mka_report.txt
    MKA_DATA_DIR=~/Desktop/MKA python scripts/download_mka_v4.py --strict

Exit codes: 0 = layout looks valid, 1 = validation problems.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mka_coatnet.config import (
    DATASET_DOI,
    DATASET_URL,
    PAPER_CLASS_COUNTS,
    PAPER_V3_TOTAL_SAMPLES,
    PLATFORMS,
    normalize_platform_name,
)

MAX_FOLDERS_SHOWN = 25


@dataclass
class PlatformStats:
    """Per-platform file statistics gathered during validation."""

    wav: int = 0
    parent_dirs: set[str] = field(default_factory=set)


@dataclass
class LayoutReport:
    """Structure-agnostic summary of an extracted MKA directory."""

    root: Path
    ext_counts: Counter[str] = field(default_factory=Counter)
    platforms: dict[str, PlatformStats] = field(default_factory=lambda: defaultdict(PlatformStats))
    unassigned_wav: int = 0
    wav_paths: list[Path] = field(default_factory=list)

    @property
    def total_wav(self) -> int:
        return self.ext_counts.get(".wav", 0)

    @property
    def missing_platforms(self) -> list[str]:
        return [p for p in PLATFORMS if p not in self.platforms or self.platforms[p].wav == 0]


def validate_layout(root: Path) -> LayoutReport:
    """Scan ``root`` and summarize files by extension and detected platform.

    The check is deliberately structure-agnostic: platforms are detected from any folder name
    along each file's relative path, and "folders" counts distinct parent directories holding
    ``.wav`` files (which equals the class count only if each class has its own folder).
    """
    report = LayoutReport(root=root)
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        report.ext_counts[suffix] += 1
        if suffix != ".wav":
            continue
        report.wav_paths.append(path)
        relative_parent = path.relative_to(root).parent
        platform = next(
            (p for p in map(normalize_platform_name, relative_parent.parts) if p is not None),
            None,
        )
        if platform is None:
            report.unassigned_wav += 1
            continue
        stats = report.platforms[platform]
        stats.wav += 1
        stats.parent_dirs.add(str(relative_parent))
    return report


def summarize_tree(root: Path, max_depth: int) -> list[str]:
    """Return an indented folder outline with per-folder file counts by extension."""
    lines: list[str] = []

    def walk(directory: Path, depth: int) -> None:
        entries = sorted(directory.iterdir(), key=lambda p: p.name.lower())
        subdirs = [e for e in entries if e.is_dir()]
        counts = Counter(e.suffix.lower() or "(none)" for e in entries if e.is_file())
        summary = ", ".join(f"{n} {ext}" for ext, n in sorted(counts.items())) or "no files"
        indent = "  " * depth
        lines.append(f"{indent}{directory.name}/  [{summary}]  ({len(subdirs)} subfolders)")
        if depth >= max_depth:
            return
        for sub in subdirs[:MAX_FOLDERS_SHOWN]:
            walk(sub, depth + 1)
        if len(subdirs) > MAX_FOLDERS_SHOWN:
            lines.append(f"{indent}  ... {len(subdirs) - MAX_FOLDERS_SHOWN} more subfolders")

    walk(root, 0)
    return lines


def sample_wav_info(report: LayoutReport, count: int = 5) -> list[str]:
    """Describe a few evenly spaced .wav files (name, sample rate, channels, duration)."""
    if not report.wav_paths:
        return []
    try:
        import soundfile as sf
    except ImportError:
        return ["(soundfile not installed; skipping audio header check)"]
    step = max(1, len(report.wav_paths) // count)
    lines: list[str] = []
    for path in report.wav_paths[::step][:count]:
        relative = path.relative_to(report.root)
        try:
            info = sf.info(str(path))
            lines.append(
                f"  {relative}  ->  {info.samplerate} Hz, {info.channels} ch, "
                f"{info.duration:.3f} s, {info.subtype}"
            )
        except (RuntimeError, OSError) as exc:
            lines.append(f"  {relative}  ->  UNREADABLE ({exc})")
    return lines


def report_lines(report: LayoutReport) -> list[str]:
    """Build the human-readable validation report."""
    lines = [f"MKA layout check: {report.root}", "", "File counts by extension:"]
    for ext, count in sorted(report.ext_counts.items(), key=lambda item: -item[1]):
        lines.append(f"  {ext or '(no extension)':<14}{count:>8}")
    header = f"{'Platform':<15}{'.wav files':>11}{'folders':>9}{'paper V3 classes':>18}"
    lines += ["", header, "-" * len(header)]
    for platform in PLATFORMS:
        stats = report.platforms.get(platform)
        wav = stats.wav if stats else 0
        folders = len(stats.parent_dirs) if stats else 0
        lines.append(f"{platform:<15}{wav:>11}{folders:>9}{PAPER_CLASS_COUNTS[platform]:>18}")
    lines += [
        "",
        f"Total .wav: {report.total_wav} | not assigned to a platform: {report.unassigned_wav}"
        f" | paper V3 total samples: {PAPER_V3_TOTAL_SAMPLES}",
        "Note: 'All Platforms' usually aggregates the others, so per-platform sums can exceed "
        "the unique clip count. Exact class/sample auditing is done in Phase 2.",
    ]
    if report.ext_counts.get(".zip", 0):
        lines.append(
            f"WARNING: {report.ext_counts['.zip']} .zip file(s) found inside the folder. "
            "Extract them too, then re-run."
        )
    if report.missing_platforms:
        missing = ", ".join(report.missing_platforms)
        lines.append(f"Platforms with no detected .wav files: {missing}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Extracted MKA V4 folder (default: $MKA_DATA_DIR, else ./data/mka_v4).",
    )
    parser.add_argument("--strict", action="store_true", help="Fail unless all platforms found.")
    parser.add_argument("--tree-depth", type=int, default=3, help="Folder outline depth.")
    parser.add_argument("--save-report", type=Path, default=None, help="Also write report here.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dest = (args.dest or Path(os.environ.get("MKA_DATA_DIR") or "data/mka_v4")).expanduser()
    if not dest.is_dir():
        print(f"ERROR: folder not found: {dest}", file=sys.stderr)
        print(f"Download from {DATASET_URL} (DOI {DATASET_DOI}), extract it, and pass --dest.")
        return 1

    report = validate_layout(dest)
    lines = report_lines(report)
    lines += ["", f"Folder outline (depth {args.tree_depth}):"]
    lines += summarize_tree(dest, args.tree_depth)
    samples = sample_wav_info(report)
    if samples:
        lines += ["", "Sample audio headers (Table 5 expects 44,100 Hz):"] + samples

    ok = report.total_wav > 0 and not (args.strict and report.missing_platforms)
    verdict = "RESULT: PASS - ready for Phase 2." if ok else "RESULT: FAIL - see messages above."
    lines += ["", verdict]
    text = "\n".join(lines)
    print(text)
    if args.save_report:
        args.save_report.expanduser().write_text(text + "\n", encoding="utf-8")
        print(f"\nReport saved to {args.save_report}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
