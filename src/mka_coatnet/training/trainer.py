"""Training engine and evaluation/export pipeline.

Features:

* Stratified 80:20 data (built in ``data.dataset``), Adam, ``nn.CrossEntropyLoss`` on raw logits.
* Mixed precision (``torch.amp``) only on CUDA GPUs with compute capability >= 7.0 (Volta or
  newer); CPU, MPS and Pascal GPUs run in float32 because AMP brings no speedup there.
* Best-checkpoint selection by validation macro-F1 (paper Section 4.1), periodic ``last.pt``
  checkpoints (model, optimizer, scaler, epoch, seed, class mapping, history) and resume.
* ``evaluate_and_export`` writes metrics (``.json``), arrays (``.npy``), plots (``.png``) and the
  Paper Table 7 comparison.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import Config
from ..data.collate import Batch
from ..data.dataset import PlatformData, build_dataloaders, build_eval_loader
from ..data.features import MelFeatureExtractor
from ..evaluation.metrics import (
    benchmark_rows,
    compute_metrics,
    confusion_matrix,
    format_benchmark_table,
    load_paper_benchmarks,
    macro_f1_from_confusion,
    roc_curves,
)
from ..evaluation.plots import (
    plot_accuracy_curves,
    plot_confusion_matrix,
    plot_loss_curves,
    plot_roc,
)
from ..utils.io import ensure_dir, save_json, save_npy


@dataclass
class FitResult:
    """Summary returned by :func:`fit`."""

    best_epoch: int
    best_val_macro_f1: float
    epochs_completed: int
    train_seconds: float
    history: list[dict[str, float]]
    best_path: Path
    last_path: Path
    interrupted: bool = False


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def amp_supported(device: torch.device) -> bool:
    """AMP is useful only on CUDA GPUs with tensor cores (compute capability >= 7.0)."""
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device)[0] >= 7


def run_slug(platform: str) -> str:
    """Folder-friendly platform name (``"All Platforms"`` -> ``"all_platforms"``)."""
    return platform.strip().lower().replace(" ", "_")


def _atomic_save(obj: Any, path: Path) -> None:
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint written by :func:`fit` (tensors and plain Python containers only)."""
    return torch.load(Path(path), map_location=device, weights_only=True)


def _checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    config: Config,
    data: PlatformData,
    history: list[dict[str, float]],
    best_f1: float,
    best_epoch: int,
    train_seconds: float,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "seed": config.seed,
        "platform": data.platform,
        "num_classes": data.num_classes,
        "class_to_idx": data.class_to_idx,
        "train_indices": [int(i) for i in data.train_indices],
        "val_indices": [int(i) for i in data.val_indices],
        "history": history,
        "best_val_macro_f1": best_f1,
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "config": config.to_dict(),
        "torch_rng_state": torch.get_rng_state(),
    }


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Run the model over a loader and return targets, predictions, probabilities, mean loss."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    targets: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    total_loss = 0.0
    count = 0
    for batch in loader:
        batch: Batch = batch.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(batch.inputs, batch.lengths)
        logits = logits.float()
        total_loss += float(criterion(logits, batch.labels).item())
        count += len(batch)
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        targets.append(batch.labels.cpu().numpy())
    y_prob = np.concatenate(probs, axis=0)
    return {
        "y_true": np.concatenate(targets),
        "y_pred": y_prob.argmax(axis=1),
        "y_prob": y_prob,
        "loss": total_loss / max(count, 1),
    }


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def fit(
    model: nn.Module,
    data: PlatformData,
    config: Config,
    device: torch.device,
    out_dir: str | Path,
    *,
    epochs: int | None = None,
    resume: str | Path | None = None,
    num_workers: int = 0,
    log_every: int = 10,
) -> FitResult:
    """Train ``model`` and keep the checkpoint with the best validation macro-F1.

    Args:
        model: Model already moved to ``device``.
        data: Datasets for one platform.
        config: Full configuration (``config.train`` holds lr, batch size, AMP, ...).
        device: Compute device.
        out_dir: Run directory; ``best.pt`` and ``last.pt`` are written here.
        epochs: Total epochs (default ``config.train.epochs``).
        resume: Optional checkpoint to continue from.
        num_workers: DataLoader workers (0 is best when features are preloaded).
        log_every: Print a log line every N epochs (the first and last always print).
    """
    train_cfg = config.train
    total_epochs = epochs if epochs is not None else train_cfg.epochs
    run_dir = ensure_dir(out_dir)
    best_path, last_path = run_dir / "best.pt", run_dir / "last.pt"

    train_loader, val_loader = build_dataloaders(
        data, train_cfg.batch_size, num_workers, config.seed, pin_memory=device.type == "cuda"
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    use_amp = bool(train_cfg.amp) and amp_supported(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, float]] = []
    best_f1, best_loss, best_epoch = -1.0, float("inf"), 0
    train_seconds = 0.0
    start_epoch = 1

    if resume is not None:
        ckpt = load_checkpoint(resume, "cpu")
        if ckpt["platform"] != data.platform or ckpt["class_to_idx"] != data.class_to_idx:
            raise ValueError("Checkpoint does not match this platform/class mapping")
        if ckpt["val_indices"] != [int(i) for i in data.val_indices]:
            raise ValueError("Checkpoint used a different train/validation split (seed or data)")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if use_amp and ckpt.get("scaler_state"):
            scaler.load_state_dict(ckpt["scaler_state"])
        history = list(ckpt["history"])
        best_f1, best_epoch = float(ckpt["best_val_macro_f1"]), int(ckpt["best_epoch"])
        best_loss = min((row["val_loss"] for row in history if row["epoch"] == best_epoch),
                        default=float("inf"))
        train_seconds = float(ckpt["train_seconds"])
        start_epoch = int(ckpt["epoch"]) + 1
        torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        print(f"Resumed from {resume} at epoch {ckpt['epoch']} (best F1 {best_f1:.4f}).")

    interrupted = False
    epoch = start_epoch - 1
    print(f"Training {data.platform}: {len(data.train)} train / {len(data.val)} val clips, "
          f"{data.num_classes} classes, device {device}, AMP {'on' if use_amp else 'off'}.")
    try:
        for epoch in range(start_epoch, total_epochs + 1):
            started = time.perf_counter()
            if train_loader.generator is not None:
                train_loader.generator.manual_seed(config.seed + epoch)
            model.train()
            loss_sum, correct, seen = 0.0, 0, 0
            for batch in train_loader:
                batch = batch.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(batch.inputs, batch.lengths)
                loss = criterion(logits.float(), batch.labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                loss_sum += float(loss.item()) * len(batch)
                correct += int((logits.argmax(dim=1) == batch.labels).sum().item())
                seen += len(batch)

            val = predict_loader(model, val_loader, device, use_amp)
            cm = confusion_matrix(val["y_true"], val["y_pred"], data.num_classes)
            val_f1 = macro_f1_from_confusion(cm)
            val_acc = float(np.trace(cm) / max(cm.sum(), 1))
            epoch_seconds = time.perf_counter() - started
            train_seconds += epoch_seconds
            history.append({
                "epoch": epoch,
                "train_loss": loss_sum / max(seen, 1),
                "train_acc": correct / max(seen, 1),
                "val_loss": val["loss"],
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "seconds": epoch_seconds,
            })

            improved = val_f1 > best_f1 or (val_f1 == best_f1 and val["loss"] < best_loss)
            if improved:
                best_f1, best_loss, best_epoch = val_f1, val["loss"], epoch
            state = None
            if improved or epoch % train_cfg.checkpoint_every == 0 or epoch == total_epochs:
                state = _checkpoint(model, optimizer, scaler, epoch, config, data, history,
                                    best_f1, best_epoch, train_seconds)
            if improved:
                _atomic_save(state, best_path)
            if state is not None and (epoch % train_cfg.checkpoint_every == 0
                                      or epoch == total_epochs):
                _atomic_save(state, last_path)

            if epoch == start_epoch or epoch % log_every == 0 or epoch == total_epochs:
                row = history[-1]
                print(f"epoch {epoch:>4}/{total_epochs} | train loss {row['train_loss']:.4f} "
                      f"acc {row['train_acc']:.4f} | val loss {row['val_loss']:.4f} "
                      f"acc {row['val_acc']:.4f} F1 {row['val_macro_f1']:.4f} | "
                      f"best F1 {best_f1:.4f} (ep {best_epoch}) | {epoch_seconds:.1f}s")
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted: saving last.pt so the run can be resumed with --resume.")
        _atomic_save(
            _checkpoint(model, optimizer, scaler, epoch, config, data, history,
                        best_f1, best_epoch, train_seconds),
            last_path,
        )
    if not best_path.exists():
        _atomic_save(
            _checkpoint(model, optimizer, scaler, epoch, config, data, history,
                        best_f1, best_epoch, train_seconds),
            best_path,
        )
    return FitResult(best_epoch, best_f1, epoch, train_seconds, history, best_path, last_path,
                     interrupted)


# --------------------------------------------------------------------------------------
# Evaluation and export
# --------------------------------------------------------------------------------------


def measure_latency(
    model: nn.Module, data: PlatformData, config: Config, device: torch.device, clips: int = 30
) -> dict[str, float]:
    """Measure batch-1 latency (ms): model only, and end-to-end from the audio file."""
    model.eval()
    samples = data.val.samples[:clips]
    extractor = MelFeatureExtractor(config.features, None)
    model_times: list[float] = []
    total_times: list[float] = []
    with torch.no_grad():
        warm = extractor.from_file(samples[0].path).unsqueeze(0).to(device)
        for _ in range(3):
            model(warm)
        for sample in samples:
            start = time.perf_counter()
            features = extractor.from_file(sample.path).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            mid = time.perf_counter()
            model(features)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            model_times.append((end - mid) * 1000)
            total_times.append((end - start) * 1000)
    return {
        "model_ms_median": float(np.median(model_times)),
        "model_ms_mean": float(np.mean(model_times)),
        "end_to_end_ms_median": float(np.median(total_times)),
        "end_to_end_ms_mean": float(np.mean(total_times)),
        "clips_timed": len(samples),
    }


def evaluate_and_export(
    model: nn.Module,
    data: PlatformData,
    config: Config,
    device: torch.device,
    out_dir: str | Path,
    history: list[dict[str, float]] | None = None,
    train_seconds: float = 0.0,
    checkpoint_info: dict[str, Any] | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate on the held-out split and on all clips, then write every artifact.

    Outputs in ``out_dir``: ``metrics.json``, ``history.json``, ``benchmark_comparison.md/.json``,
    ``{val,full}_{targets,predictions,probabilities,confusion_matrix}.npy`` and PNG plots.
    The ``full`` subset contains the training clips and is reported only for comparability with
    the paper's Table 7; ``val`` is the honest held-out estimate.
    """
    run_dir = ensure_dir(out_dir)
    batch = batch_size or config.train.batch_size
    names = [data.idx_to_class[i] for i in range(data.num_classes)]
    use_amp = False  # evaluation always runs in float32 for exact, comparable numbers
    results: dict[str, Any] = {}
    subsets = {"val": data.val, "full": data.full}
    for tag, dataset in subsets.items():
        pred = predict_loader(model, build_eval_loader(dataset, batch), device, use_amp)
        cm = confusion_matrix(pred["y_true"], pred["y_pred"], data.num_classes)
        results[tag] = compute_metrics(
            pred["y_true"], pred["y_pred"], data.num_classes, pred["y_prob"], names
        )
        results[tag]["loss"] = pred["loss"]
        save_npy(pred["y_true"], run_dir / f"{tag}_targets.npy")
        save_npy(pred["y_pred"], run_dir / f"{tag}_predictions.npy")
        save_npy(pred["y_prob"].astype(np.float32), run_dir / f"{tag}_probabilities.npy")
        save_npy(cm, run_dir / f"{tag}_confusion_matrix.npy")
        label = "held-out 20%" if tag == "val" else "full platform (includes training clips)"
        plot_confusion_matrix(cm, names, run_dir / f"{tag}_confusion_matrix.png",
                              f"{data.platform}: confusion matrix, {label}")
        plot_roc(roc_curves(pred["y_true"], pred["y_prob"], data.num_classes),
                 run_dir / f"{tag}_roc.png", f"{data.platform}: OvR ROC, {label}")

    if history:
        plot_accuracy_curves(history, run_dir / "accuracy_curves.png",
                             f"{data.platform}: accuracy")
        plot_loss_curves(history, run_dir / "loss_curves.png", f"{data.platform}: loss")
        save_json(history, run_dir / "history.json")

    train_minutes = train_seconds / 60.0
    rows = benchmark_rows(data.platform, results["val"], results["full"], train_minutes,
                          load_paper_benchmarks())
    table = format_benchmark_table(rows, data.platform, data.num_classes)
    (run_dir / "benchmark_comparison.md").write_text(table + "\n", encoding="utf-8")
    save_json(rows, run_dir / "benchmark_comparison.json")

    latency = measure_latency(model, data, config, device)
    summary = {
        "platform": data.platform,
        "num_classes": data.num_classes,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "device": str(device),
        "seed": config.seed,
        "split": {
            "val_fraction": config.data.val_fraction,
            "train": len(data.train),
            "val": len(data.val),
            "full": len(data.full),
        },
        "training_minutes": train_minutes,
        "checkpoint": checkpoint_info or {},
        "latency_ms": latency,
        "val": results["val"],
        "full": results["full"],
        "notes": [
            "val = stratified 20% hold-out (honest generalization estimate).",
            "full = all clips of the platform including training clips (optimistic; comparable "
            "to how paper Table 7 appears to be computed).",
            "Precision/recall/F1/specificity in the paper comparison are support-weighted.",
        ],
    }
    save_json(summary, run_dir / "metrics.json")
    summary["benchmark_table"] = table
    return summary
