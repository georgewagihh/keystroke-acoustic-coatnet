#!/usr/bin/env python3
"""Evaluate a saved checkpoint and export metrics, .npy arrays, plots and the Table 7 diff.

Examples:
    python scripts/evaluate.py --checkpoint runs/hp/best.pt --data-dir data/mka_v4
    python scripts/evaluate.py --checkpoint runs/hp_smoke/best.pt --smoke-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mka_coatnet.config import Config, ConfigError, resolve_data_dir
from mka_coatnet.data.dataset import build_platform_data
from mka_coatnet.data.parser import parse_dataset
from mka_coatnet.models.coatnet import build_model
from mka_coatnet.training.trainer import evaluate_and_export, load_checkpoint
from mka_coatnet.utils.seed import seed_everything, select_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="best.pt or last.pt.")
    parser.add_argument("--data-dir", type=Path, default=None, help="MKA root (or $MKA_DATA_DIR).")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Mel-spectrogram cache dir.")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Default: eval_<name> beside the checkpoint."
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--smoke-test", action="store_true", help="Rebuild the smoke-test subset.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.checkpoint.is_file():
        print(f"ERROR: checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 1
    device = select_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, device)
    config = Config.from_dict(ckpt["config"])
    if args.data_dir:
        config.data.data_dir = str(args.data_dir)
    elif not config.data.data_dir:
        import os

        config.data.data_dir = os.environ.get("MKA_DATA_DIR")
    if args.cache_dir:
        config.data.cache_dir = str(args.cache_dir)
    seed_everything(int(ckpt["seed"]))
    try:
        catalog = parse_dataset(resolve_data_dir(config))
    except (ConfigError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    data = build_platform_data(
        catalog,
        ckpt["platform"],
        config.features,
        config.data.val_fraction,
        int(ckpt["seed"]),
        cache_dir=config.data.cache_dir,
        max_samples=config.train.smoke_max_samples if args.smoke_test else None,
        preload=True,
        progress=True,
    )
    if data.class_to_idx != ckpt["class_to_idx"] or [
        int(i) for i in data.val_indices
    ] != ckpt["val_indices"]:
        print("ERROR: dataset/split differs from the one used for training "
              "(try --smoke-test for smoke checkpoints, or check --data-dir).", file=sys.stderr)
        return 1

    model = build_model(data.num_classes, config.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    out_dir = args.out_dir or args.checkpoint.parent / f"eval_{args.checkpoint.stem}"
    summary = evaluate_and_export(
        model, data, config, device, out_dir,
        history=ckpt["history"],
        train_seconds=float(ckpt["train_seconds"]),
        checkpoint_info={"epoch": int(ckpt["epoch"]), "best_epoch": int(ckpt["best_epoch"]),
                         "val_macro_f1_best": float(ckpt["best_val_macro_f1"]),
                         "which": args.checkpoint.stem},
    )
    print(summary["benchmark_table"])
    print(f"\nArtifacts written to: {out_dir.resolve()}")
    print("RESULT: PASS - evaluation finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
