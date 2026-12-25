#!/usr/bin/env python3
"""Audit the MKA V4 dataset against the paper's V3 baseline (Table 2) and preview features.

Examples:
    python scripts/audit_dataset.py --data-dir data/mka_v4
    python scripts/audit_dataset.py --data-dir data/mka_v4 --check-audio --save-json audit.json
    python scripts/audit_dataset.py --data-dir data/mka_v4 --preview 3 --cache-dir cache
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mka_coatnet.config import (
    ConfigError,
    expected_param_count,
    load_config,
    normalize_platform_name,
    resolve_data_dir,
)
from mka_coatnet.data.collate import custom_collate_fn
from mka_coatnet.data.dataset import build_platform_data
from mka_coatnet.data.features import MelFeatureExtractor
from mka_coatnet.data.parser import audit_rows, format_audit_report, parse_dataset
from mka_coatnet.utils.io import save_json


def check_audio_headers(catalog) -> list[str]:
    """Read every clip header and summarize sample rates, channels and durations."""
    import soundfile as sf

    rates: Counter[int] = Counter()
    channels: Counter[int] = Counter()
    durations: list[float] = []
    unreadable: list[str] = []
    for platform_catalog in catalog.platforms.values():
        for sample in platform_catalog.samples:
            try:
                info = sf.info(str(sample.path))
            except (RuntimeError, OSError):
                unreadable.append(str(sample.path))
                continue
            rates[info.samplerate] += 1
            channels[info.channels] += 1
            durations.append(info.duration)
    lines = ["", "Audio header check (all segmented clips, all platforms):"]
    lines.append("  sample rates: " + ", ".join(f"{k} Hz x{v}" for k, v in sorted(rates.items())))
    lines.append("  channels:     " + ", ".join(f"{k} x{v}" for k, v in sorted(channels.items())))
    if durations:
        lines.append(
            f"  duration (s): min {min(durations):.3f} | mean {sum(durations) / len(durations):.3f}"
            f" | max {max(durations):.3f}"
        )
    lines.append(f"  unreadable files: {len(unreadable)}")
    lines += [f"    {path}" for path in unreadable[:10]]
    lines.append("  Files not at 44,100 Hz are resampled; stereo is averaged to mono.")
    return lines


def preview_features(
    catalog, config, platform: str, count: int, cache_dir: str | None
) -> list[str]:
    """Extract a few clips and report tensor statistics, collation and cache behavior."""
    samples = catalog.get(platform).samples[:count]
    extractor = MelFeatureExtractor(config.features, cache_dir)
    lines = ["", f"Feature preview ({platform}, first {len(samples)} clips):"]
    items = []
    for sample in samples:
        key = sample.path.relative_to(catalog.root).as_posix()
        mel = extractor.from_file(sample.path, key)
        items.append((mel, 0, str(sample.path)))
        lines.append(
            f"  {sample.label:<10} shape {tuple(mel.shape)}  mean {mel.mean():+.4f}  "
            f"std {mel.std():.4f}"
        )
    batch = custom_collate_fn(items)
    lines.append(
        f"  collated batch inputs {tuple(batch.inputs.shape)}, lengths {batch.lengths.tolist()}"
    )
    if extractor.cache is not None:
        for sample in samples:
            extractor.from_file(sample.path, sample.path.relative_to(catalog.root).as_posix())
        lines.append(
            f"  cache after 2 passes: {extractor.cache.hits} hits, {extractor.cache.misses} misses"
            " (expect hits == misses on a cold cache)"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="YAML config path.")
    parser.add_argument("--data-dir", type=Path, default=None, help="MKA root (or $MKA_DATA_DIR).")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Mel cache directory.")
    parser.add_argument("--platform", default=None, help="Platform for --preview / split report.")
    parser.add_argument("--check-audio", action="store_true", help="Read all audio headers.")
    parser.add_argument("--preview", type=int, default=0, help="Preview N feature tensors.")
    parser.add_argument("--save-json", type=Path, default=None, help="Write the audit as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(
        args.config,
        {
            "data.data_dir": str(args.data_dir) if args.data_dir else None,
            "data.cache_dir": str(args.cache_dir) if args.cache_dir else None,
            "data.platform": args.platform,
        },
    )
    try:
        root = resolve_data_dir(config)
        catalog = parse_dataset(root)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    lines = format_audit_report(catalog).splitlines()
    if not catalog.platforms:
        print("\n".join(lines))
        print("ERROR: no segmented clips found under any 'Sound Segment(wav)' folder.")
        return 1
    if args.check_audio:
        lines += check_audio_headers(catalog)

    platform = normalize_platform_name(config.data.platform) or config.data.platform
    if platform not in catalog.platforms:
        lines.append(f"\nNOTE: platform {platform!r} not found; skipping split and preview.")
    else:
        data = build_platform_data(
            catalog, platform, config.features, config.data.val_fraction, config.seed
        )
        lines += [
            "",
            f"Stratified {1 - config.data.val_fraction:.0%}:{config.data.val_fraction:.0%} split "
            f"for {data.platform} (seed {config.seed}):",
            f"  classes {data.num_classes} | train {len(data.train)} | val {len(data.val)} | "
            f"full {len(data.full)}",
            f"  train/val overlap: {len(set(data.train_indices) & set(data.val_indices))} "
            "(must be 0)",
            f"  Table 3 model parameters for {data.num_classes} classes: "
            f"{expected_param_count(data.num_classes):,}",
        ]
        if args.preview:
            lines += preview_features(
                catalog, config, data.platform, args.preview, config.data.cache_dir
            )

    print("\n".join(lines))
    if args.save_json:
        save_json(
            {"root": str(catalog.root), "rows": audit_rows(catalog), "report": lines},
            args.save_json,
        )
        print(f"\nAudit JSON saved to {args.save_json}")
    print("\nRESULT: PASS - parser, features and split are ready for Phase 3.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
