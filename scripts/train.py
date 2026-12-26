#!/usr/bin/env python3
"""Train the Table 3 CoAtNet on one MKA platform and export metrics, arrays and plots.

Examples:
    python scripts/train.py --data-dir data/mka_v4 --platform HP --cache-dir cache --smoke-test
    python scripts/train.py --data-dir data/mka_v4 --platform HP --cache-dir cache
    python scripts/train.py --data-dir data/mka_v4 --platform HP --resume auto
    python scripts/train.py --platform MSI --epochs 100 --device cpu --threads 4

Outputs go to ``runs/<platform>/`` (best.pt, last.pt, metrics.json, *.npy, *.png).
Defensive research use only: the tool classifies isolated keystroke clips from a public dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from mka_coatnet.config import (
    PLATFORMS,
    ConfigError,
    dump_config,
    expected_param_count,
    load_config,
    normalize_platform_name,
    resolve_data_dir,
)
from mka_coatnet.data.dataset import build_platform_data
from mka_coatnet.data.parser import parse_dataset
from mka_coatnet.models.coatnet import build_model, count_parameters
from mka_coatnet.training.trainer import (
    evaluate_and_export,
    fit,
    load_checkpoint,
    run_slug,
)
from mka_coatnet.utils.seed import seed_everything, select_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="YAML config path.")
    parser.add_argument("--data-dir", type=Path, default=None, help="MKA root (or $MKA_DATA_DIR).")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Mel-spectrogram cache dir.")
    parser.add_argument("--platform", default=None, help=f"One of: {', '.join(PLATFORMS)}.")
    parser.add_argument("--epochs", type=int, default=None, help="Epochs (paper: 600).")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (paper: 16).")
    parser.add_argument("--lr", type=float, default=None, help="Adam learning rate (1e-3).")
    parser.add_argument("--val-fraction", type=float, default=None, help="Validation share (0.2).")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers.")
    parser.add_argument("--no-preload", action="store_true", help="Do not keep features in RAM.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision.")
    parser.add_argument("--deterministic", action="store_true", help="Deterministic algorithms.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Runs root (default: runs).")
    parser.add_argument("--run-name", default=None, help="Run folder name (default: platform).")
    parser.add_argument("--checkpoint-every", type=int, default=None, help="last.pt interval.")
    parser.add_argument("--log-every", type=int, default=10, help="Print every N epochs.")
    parser.add_argument("--resume", default=None, help="Checkpoint path, or 'auto' for last.pt.")
    parser.add_argument("--smoke-test", action="store_true", help="Tiny, fast end-to-end run.")
    parser.add_argument("--skip-final-eval", action="store_true", help="Train only.")
    parser.add_argument(
        "--no-eval-last", action="store_true", help="Skip evaluating last.pt (final epoch)."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(
        args.config,
        {
            "seed": args.seed,
            "deterministic": True if args.deterministic else None,
            "data.data_dir": str(args.data_dir) if args.data_dir else None,
            "data.cache_dir": str(args.cache_dir) if args.cache_dir else None,
            "data.platform": args.platform,
            "data.val_fraction": args.val_fraction,
            "data.num_workers": args.num_workers,
            "train.epochs": args.epochs,
            "train.batch_size": args.batch_size,
            "train.lr": args.lr,
            "train.amp": False if args.no_amp else None,
            "train.checkpoint_every": args.checkpoint_every,
            "train.output_dir": str(args.output_dir) if args.output_dir else None,
        },
    )
    platform = normalize_platform_name(config.data.platform)
    if platform is None:
        print(f"ERROR: unknown platform {config.data.platform!r}", file=sys.stderr)
        return 1

    seed_everything(config.seed, config.deterministic)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = select_device(args.device)
    try:
        catalog = parse_dataset(resolve_data_dir(config))
    except (ConfigError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    preload = not args.no_preload
    data = build_platform_data(
        catalog,
        platform,
        config.features,
        config.data.val_fraction,
        config.seed,
        cache_dir=config.data.cache_dir,
        max_samples=config.train.smoke_max_samples if args.smoke_test else None,
        preload=preload,
        progress=True,
    )
    model = build_model(data.num_classes, config.model).to(device)
    params = count_parameters(model)
    if params != expected_param_count(data.num_classes):
        print(f"ERROR: unexpected parameter count {params:,}", file=sys.stderr)
        return 1
    print(f"Model: {params:,} trainable parameters for {data.num_classes} classes "
          f"(matches Table 3 formula). Torch threads: {torch.get_num_threads()}.")

    epochs = config.train.epochs
    if args.smoke_test and args.epochs is None:
        epochs = config.train.smoke_epochs
    run_name = args.run_name or (run_slug(platform) + ("_smoke" if args.smoke_test else ""))
    out_dir = Path(config.train.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(dump_config(config), encoding="utf-8")

    resume = None
    if args.resume:
        resume = out_dir / "last.pt" if args.resume == "auto" else Path(args.resume)
        if args.resume == "auto" and not resume.exists():
            print("No last.pt to resume from; starting a new run.")
            resume = None

    result = fit(
        model, data, config, device, out_dir,
        epochs=epochs,
        resume=resume,
        num_workers=0 if preload else config.data.num_workers,
        log_every=args.log_every,
    )
    print(f"\nTraining time (cumulative): {result.train_seconds / 60:.1f} min | best val "
          f"macro-F1 {result.best_val_macro_f1:.4f} at epoch {result.best_epoch}")
    if result.interrupted:
        print(f"Run interrupted. Continue with:\n  python scripts/train.py --platform "
              f"\"{platform}\" --resume auto" + (" --smoke-test" if args.smoke_test else ""))
        return 130
    if args.skip_final_eval:
        return 0

    ckpt = load_checkpoint(result.best_path, device)
    model.load_state_dict(ckpt["model_state"])
    summary = evaluate_and_export(
        model, data, config, device, out_dir,
        history=result.history,
        train_seconds=result.train_seconds,
        checkpoint_info={"epoch": result.best_epoch, "epochs_completed": result.epochs_completed,
                         "val_macro_f1": result.best_val_macro_f1, "which": "best"},
    )
    val, full = summary["val"], summary["full"]
    print(f"\nHeld-out 20%: accuracy {val['accuracy']:.4f} | weighted F1 {val['f1_weighted']:.4f}"
          f" | macro F1 {val['f1_macro']:.4f} | micro-AUC {val['micro_auc']:.4f}")
    print(f"Full platform: accuracy {full['accuracy']:.4f} | weighted F1 "
          f"{full['f1_weighted']:.4f} | micro-AUC {full['micro_auc']:.4f}")
    latency = summary["latency_ms"]
    print(f"Latency (batch 1, {device}): model {latency['model_ms_median']:.1f} ms | "
          f"end-to-end {latency['end_to_end_ms_median']:.1f} ms (paper: ~42 ms on RTX 3060)\n")
    print(summary["benchmark_table"])

    if not args.no_eval_last and result.last_path.exists():
        last_ckpt = load_checkpoint(result.last_path, device)
        model.load_state_dict(last_ckpt["model_state"])
        last = evaluate_and_export(
            model, data, config, device, out_dir / "eval_last",
            history=result.history,
            train_seconds=result.train_seconds,
            checkpoint_info={"epoch": int(last_ckpt["epoch"]), "which": "last"},
        )
        print(f"\nFinal epoch ({last_ckpt['epoch']}, last.pt): held-out accuracy "
              f"{last['val']['accuracy']:.4f} | full-platform accuracy "
              f"{last['full']['accuracy']:.4f} | full-platform weighted F1 "
              f"{last['full']['f1_weighted']:.4f}")
        print("(Paper Table 7 appears to report the final-epoch model scored on all clips.)")
    print(f"\nArtifacts written to: {out_dir.resolve()}")
    print("RESULT: PASS - training and export finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
