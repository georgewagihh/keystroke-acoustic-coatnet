"""Recursive parser for the MKA V4 directory layout.

Observed V4 layout (one block per platform; the aggregated set lives in ``All Dataset``)::

    <root>/MKA datasets/<platform>/Sound Segment(wav)/<class folder>/<clip>.wav
    <root>/MKA datasets/<platform>/Raw data/...               (long recordings; ignored)
    <root>/MKA datasets/<platform>/Sound Segment(.matrix)/... (precomputed features; ignored)
    <root>/MKA datasets/<platform>/Sound Segment Metadata(.txt)/... (metadata; ignored)

Only the segmented clips in ``Sound Segment(wav)`` are used for training. The class label is the
name of the folder that directly contains the clip. All other files are cataloged by extension
and ignored. Nothing here depends on absolute paths: the dataset root is always passed in.
"""

from __future__ import annotations

import os
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..config import (
    PAPER_CLASS_COUNTS,
    PAPER_V3_TOTAL_SAMPLES,
    PLATFORMS,
    normalize_platform_name,
)

WAV_SUFFIX = ".wav"


def _squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_segment_wav_dir(name: str) -> bool:
    """True for the folder that holds segmented clips (for example ``Sound Segment(wav)``)."""
    key = _squash(name)
    return key.startswith("soundsegment") and key.endswith("wav") and "matrix" not in key


def looks_like_wav(path: Path) -> bool:
    """True when the file starts with a RIFF/WAVE header (used for files missing ``.wav``)."""
    try:
        with path.open("rb") as handle:
            head = handle.read(12)
    except OSError:
        return False
    return len(head) == 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"


def is_raw_dir(name: str) -> bool:
    """True for folders holding long raw recordings (for example ``Raw data``)."""
    return _squash(name).startswith("raw")


@dataclass(frozen=True)
class Sample:
    """One labeled keystroke clip."""

    path: Path
    platform: str
    label: str


@dataclass
class PlatformCatalog:
    """All segmented clips of one platform."""

    platform: str
    samples: list[Sample] = field(default_factory=list)

    @property
    def classes(self) -> list[str]:
        """Sorted unique class labels (case-insensitive order, then exact)."""
        return sorted({s.label for s in self.samples}, key=lambda x: (x.casefold(), x))

    @property
    def class_to_idx(self) -> dict[str, int]:
        return {label: idx for idx, label in enumerate(self.classes)}

    def per_class_counts(self) -> Counter[str]:
        return Counter(s.label for s in self.samples)


@dataclass
class DatasetCatalog:
    """Result of parsing an MKA directory tree."""

    root: Path
    platforms: dict[str, PlatformCatalog] = field(default_factory=dict)
    raw_wav_counts: Counter[str] = field(default_factory=Counter)
    ignored_ext_counts: Counter[str] = field(default_factory=Counter)
    unlabeled_segment_wavs: int = 0
    extensionless_wavs: int = 0

    def get(self, platform: str) -> PlatformCatalog:
        """Return a platform catalog or raise a helpful ``KeyError``."""
        canonical = normalize_platform_name(platform)
        if canonical is None or canonical not in self.platforms:
            available = ", ".join(sorted(self.platforms)) or "none"
            raise KeyError(f"Platform {platform!r} not found. Available platforms: {available}")
        return self.platforms[canonical]

    @property
    def total_platform_samples(self) -> int:
        """Samples summed over the six individual platforms (excludes ``All Platforms``)."""
        return sum(len(c.samples) for p, c in self.platforms.items() if p != "All Platforms")


def _platform_for(parts_before: tuple[str, ...], root: Path) -> str | None:
    """Pick the platform from the folders above the segment directory (closest first)."""
    for part in reversed((root.name, *parts_before)):
        platform = normalize_platform_name(part)
        if platform is not None:
            return platform
    return None


def parse_dataset(root: str | Path) -> DatasetCatalog:
    """Walk ``root`` once and catalog every segmented clip, raw recording and ignored file."""
    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root_path}")

    catalog = DatasetCatalog(root=root_path)
    platforms: dict[str, list[Sample]] = defaultdict(list)

    for dirpath, _dirnames, filenames in os.walk(root_path):
        directory = Path(dirpath)
        parts = directory.relative_to(root_path).parts
        segment_idx = next((i for i, part in enumerate(parts) if is_segment_wav_dir(part)), None)
        raw_idx = next((i for i, part in enumerate(parts) if is_raw_dir(part)), None)

        for filename in sorted(filenames):
            suffix = Path(filename).suffix.lower()
            if suffix != WAV_SUFFIX:
                # MKA V4 contains valid WAV clips without an extension (for example Lenovo
                # Lalt/Ralt). Inside segment folders they are accepted by their RIFF header.
                if suffix == "" and segment_idx is not None and looks_like_wav(
                    directory / filename
                ):
                    catalog.extensionless_wavs += 1
                else:
                    catalog.ignored_ext_counts[suffix or "(no extension)"] += 1
                    continue
            if segment_idx is not None:
                platform = _platform_for(parts[:segment_idx], root_path)
                if platform is None or len(parts) <= segment_idx + 1:
                    catalog.unlabeled_segment_wavs += 1
                    continue
                label = parts[segment_idx + 1]
                platforms[platform].append(Sample(directory / filename, platform, label))
            elif raw_idx is not None:
                platform = _platform_for(parts[:raw_idx], root_path) or "unknown"
                catalog.raw_wav_counts[platform] += 1
            else:
                catalog.ignored_ext_counts[".wav (outside segment folders)"] += 1

    for platform in PLATFORMS:
        if platform in platforms:
            samples = sorted(platforms[platform], key=lambda s: (s.label.casefold(), s.path.name))
            catalog.platforms[platform] = PlatformCatalog(platform, samples)
    return catalog


def audit_rows(catalog: DatasetCatalog) -> list[dict[str, object]]:
    """Return one audit record per platform comparing V4 against the paper's V3 Table 2."""
    rows: list[dict[str, object]] = []
    all_classes = (
        {c.casefold() for c in catalog.platforms["All Platforms"].classes}
        if "All Platforms" in catalog.platforms
        else set()
    )
    for platform in PLATFORMS:
        cat = catalog.platforms.get(platform)
        if cat is None:
            rows.append(
                {
                    "platform": platform,
                    "samples": 0,
                    "classes": 0,
                    "paper_classes": PAPER_CLASS_COUNTS[platform],
                    "class_delta": -PAPER_CLASS_COUNTS[platform],
                    "min_per_class": 0,
                    "median_per_class": 0.0,
                    "max_per_class": 0,
                    "raw_wavs_ignored": catalog.raw_wav_counts.get(platform, 0),
                    "classes_not_in_all": [],
                    "classes_below_2": [],
                }
            )
            continue
        counts = cat.per_class_counts()
        values = list(counts.values())
        rows.append(
            {
                "platform": platform,
                "samples": len(cat.samples),
                "classes": len(counts),
                "paper_classes": PAPER_CLASS_COUNTS[platform],
                "class_delta": len(counts) - PAPER_CLASS_COUNTS[platform],
                "min_per_class": min(values),
                "median_per_class": float(statistics.median(values)),
                "max_per_class": max(values),
                "raw_wavs_ignored": catalog.raw_wav_counts.get(platform, 0),
                "classes_not_in_all": (
                    sorted(c for c in counts if c.casefold() not in all_classes)
                    if all_classes and platform != "All Platforms"
                    else []
                ),
                "classes_below_2": sorted(c for c, n in counts.items() if n < 2),
            }
        )
    return rows


def format_audit_report(catalog: DatasetCatalog) -> str:
    """Render the V4-vs-V3 audit as a text report."""
    rows = audit_rows(catalog)
    header = (
        f"{'Platform':<15}{'samples':>8}{'classes':>8}{'paper':>7}{'delta':>7}"
        f"{'min/cls':>9}{'med/cls':>9}{'max/cls':>9}{'raw ign.':>10}"
    )
    lines = [
        f"MKA V4 audit: {catalog.root}",
        "Only clips under 'Sound Segment(wav)/<class>/' are samples; raw recordings and",
        ".matrix/.txt companions are cataloged and ignored.",
        "",
        header,
        "-" * len(header),
    ]
    for row in rows:
        lines.append(
            f"{row['platform']:<15}{row['samples']:>8}{row['classes']:>8}"
            f"{row['paper_classes']:>7}{row['class_delta']:>+7}"
            f"{row['min_per_class']:>9}{row['median_per_class']:>9.1f}"
            f"{row['max_per_class']:>9}{row['raw_wavs_ignored']:>10}"
        )
    v4_total = catalog.total_platform_samples
    lines += [
        "",
        f"V4 samples over the six platforms: {v4_total}",
        f"Paper V3 baseline (Table 2 total): {PAPER_V3_TOTAL_SAMPLES}"
        f"  ->  difference {v4_total - PAPER_V3_TOTAL_SAMPLES:+d}",
    ]
    if "All Platforms" in catalog.platforms:
        n_all = len(catalog.platforms["All Platforms"].samples)
        lines.append(f"'All Platforms' aggregate set: {n_all} samples")
    for row in rows:
        if row["classes_below_2"]:
            lines.append(
                f"WARNING {row['platform']}: classes with <2 clips "
                f"(cannot be stratified): {row['classes_below_2']}"
            )
        if row["classes_not_in_all"]:
            lines.append(
                f"NOTE {row['platform']}: class folders not found in 'All Platforms' "
                f"(naming differences?): {row['classes_not_in_all']}"
            )
    if catalog.extensionless_wavs:
        lines.append(
            f"NOTE: {catalog.extensionless_wavs} extensionless files inside 'Sound Segment(wav)' "
            "were accepted as WAV clips (valid RIFF/WAVE header)."
        )
    if catalog.unlabeled_segment_wavs:
        lines.append(f"NOTE: {catalog.unlabeled_segment_wavs} .wav files had no class folder.")
    ignored = ", ".join(f"{k}: {v}" for k, v in sorted(catalog.ignored_ext_counts.items()))
    lines.append(f"Ignored companion/other files by extension: {ignored or 'none'}")
    return "\n".join(lines)
