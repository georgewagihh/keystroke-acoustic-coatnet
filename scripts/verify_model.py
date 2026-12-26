#!/usr/bin/env python3
"""Verify the Table 3 / Fig. 2 CoAtNet: shapes, exact parameter counts, masking and gradients.

Examples:
    python scripts/verify_model.py
    python scripts/verify_model.py --num-classes 68 --benchmark
    python scripts/verify_model.py --device cpu --frames 87 --batch-size 16

Exit code 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from torch import nn

from mka_coatnet.config import PAPER_CLASS_COUNTS, expected_param_count, load_config
from mka_coatnet.models.coatnet import ImprovedCoAtNet, build_model, count_parameters
from mka_coatnet.utils.seed import seed_everything, select_device

PAPER_PARAMS = {71: 277_735, 70: 277_702, 61: 277_405}
PAPER_INFERENCE_MS = 42.0  # paper: ~42 ms per inference on an NVIDIA RTX 3060


def layer_table(model: ImprovedCoAtNet, x: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    """Run one forward pass with hooks and return a layer-by-layer shape/parameter table."""
    rows: list[tuple[str, str, str, int]] = []
    handles = []
    for name in ("conv", "bn", "act", "pool", "to_tokens", "encoder", "seq_pool", "classifier"):
        module = getattr(model, name)

        def hook(mod: nn.Module, _inputs: object, output: torch.Tensor, label: str = name) -> None:
            shape = str(tuple(output.shape))
            rows.append((label, type(mod).__name__, shape, count_parameters(mod)))

        handles.append(module.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(x, lengths)
    for handle in handles:
        handle.remove()
    header = f"{'Layer':<12}{'Type':<20}{'Output shape':<26}{'Params':>10}"
    lines = [header, "-" * len(header), f"{'input':<12}{'-':<20}{str(tuple(x.shape)):<26}{0:>10}"]
    lines += [f"{n:<12}{t:<20}{s:<26}{p:>10,}" for n, t, s, p in rows]
    lines.append(f"{'TOTAL':<12}{'':<20}{'':<26}{count_parameters(model):>10,}")
    return lines


def run_checks(args: argparse.Namespace) -> tuple[list[str], bool]:
    """Execute all verification checks; return report lines and the overall verdict."""
    config = load_config(args.config)
    seed_everything(config.seed)
    device = select_device(args.device)
    results: list[tuple[bool, str]] = []

    def check(condition: bool, label: str, detail: str = "") -> None:
        results.append((bool(condition), f"{label}{': ' + detail if detail else ''}"))

    threads = torch.get_num_threads()
    lines = [f"Device: {device} | torch {torch.__version__} | threads {threads}", ""]
    model = build_model(args.num_classes, config.model).to(device)

    batch = args.batch_size
    x = torch.randn(batch, 1, config.features.n_mels, args.frames, device=device)
    lengths = torch.full((batch,), args.frames, dtype=torch.long, device=device)
    lengths[: batch // 2] = max(2, int(args.frames * 0.8) // 2 * 2)  # some shorter (padded) clips
    lines += layer_table(model, x, lengths)

    # 1. exact parameter counts (paper Table 3)
    total = count_parameters(model)
    check(total == expected_param_count(args.num_classes), "parameter formula",
          f"{total:,} == {expected_param_count(args.num_classes):,} for {args.num_classes} classes")
    for classes, paper in PAPER_PARAMS.items():
        counted = count_parameters(build_model(classes, config.model))
        check(counted == paper, f"paper parameter count ({classes} classes)",
              f"{counted:,} == {paper:,}")
    blocks = {
        "Conv2d": (model.conv, 320),
        "BatchNorm2d": (model.bn, 64),
        "TransformerEncoder": (model.encoder, 275_008),
        "Linear": (model.classifier, 33 * args.num_classes),
    }
    for label, (module, expected) in blocks.items():
        check(count_parameters(module) == expected, f"{label} parameters",
              f"{count_parameters(module):,} == {expected:,}")

    # 2. shapes, logits and probabilities
    model.train()
    logits = model(x, lengths)
    shape = tuple(logits.shape)
    check(shape == (batch, args.num_classes), "logits shape", str(shape))
    probs = model.predict_proba(x, lengths)
    check(torch.allclose(probs.sum(dim=-1), torch.ones(batch, device=device), atol=1e-5),
          "predict_proba rows sum to 1")
    check(bool(model.training), "predict_proba restores training mode")

    # 3. loss, backward pass, gradients on every parameter
    labels = torch.randint(0, args.num_classes, (batch,), device=device)
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    check(torch.isfinite(loss).item() and not missing, "loss finite and all gradients present",
          f"loss {loss.item():.4f}" + (f", missing {missing}" if missing else ""))

    # 4. padding invariance (exact for even frame counts)
    model.eval()
    clip = torch.randn(1, 1, config.features.n_mels, 86, device=device)
    padded = torch.zeros(1, 1, config.features.n_mels, args.frames, device=device)
    padded[..., :86] = clip
    with torch.no_grad():
        diff = (model(clip, torch.tensor([86], device=device))
                - model(padded, torch.tensor([86], device=device))).abs().max().item()
    check(args.frames < 86 or diff < 1e-5, "padding mask invariance (86-frame clip)",
          f"max |logit diff| = {diff:.2e}")

    # 5. other class counts used in this project
    notes = [
        f"{name}: {n} classes -> {expected_param_count(n):,} parameters"
        for name, n in PAPER_CLASS_COUNTS.items()
    ]
    lines += ["", "Parameter counts for the paper's class counts (Table 2):", *notes]

    lines.append("")
    for ok, label in results:
        lines.append(f"[{'ok' if ok else 'FAIL'}] {label}")

    if args.benchmark:
        lines += ["", *benchmark(model, config.features.n_mels, args.frames, batch, device)]
    return lines, all(ok for ok, _ in results)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark(
    model: ImprovedCoAtNet, n_mels: int, frames: int, batch: int, device: torch.device
) -> list[str]:
    """Time single-clip inference and one training step."""
    model.eval()
    clip = torch.randn(1, 1, n_mels, frames, device=device)
    with torch.no_grad():
        for _ in range(5):
            model(clip)
        _sync(device)
        start = time.perf_counter()
        for _ in range(50):
            model(clip)
        _sync(device)
    infer_ms = (time.perf_counter() - start) / 50 * 1000

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(batch, 1, n_mels, frames, device=device)
    y = torch.randint(0, model.num_classes, (batch,), device=device)
    for step in range(25):
        if step == 5:
            _sync(device)
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        nn.CrossEntropyLoss()(model(x), y).backward()
        optimizer.step()
    _sync(device)
    step_ms = (time.perf_counter() - start) / 20 * 1000
    return [
        f"Single-clip inference: {infer_ms:.1f} ms on {device} (paper: ~{PAPER_INFERENCE_MS:.0f} ms"
        " on an RTX 3060)",
        f"Training step (batch {batch}): {step_ms:.1f} ms on {device}",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None, help="YAML config path.")
    parser.add_argument("--num-classes", type=int, default=71, help="Output classes (HP = 71).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--frames", type=int, default=87, help="Time frames of the test input.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--benchmark", action="store_true", help="Also time inference/training.")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads to use.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    lines, passed = run_checks(args)
    print("\n".join(lines))
    print("\nRESULT: PASS - model matches Table 3 / Fig. 2." if passed else "\nRESULT: FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
