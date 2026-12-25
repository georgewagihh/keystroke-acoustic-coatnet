"""Reproducibility and runtime-environment helpers (seeding and device selection)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA).

    Args:
        seed: Global seed.
        deterministic: If True, request deterministic cuDNN/PyTorch algorithms (slower).
            Unsupported ops only warn instead of raising.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """``DataLoader`` ``worker_init_fn`` that derives NumPy/random seeds from the torch seed."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Return a seeded ``torch.Generator`` for reproducible ``DataLoader`` shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def select_device(preference: str = "auto") -> torch.device:
    """Pick the compute device.

    Args:
        preference: ``"auto"`` (CUDA, then MPS, then CPU), ``"cuda"``, ``"mps"`` or ``"cpu"``.
            An unavailable explicit choice falls back to CPU.
    """
    choice = preference.lower()
    if choice not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unknown device preference: {preference!r}")
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if choice in {"auto", "cuda"} and torch.cuda.is_available():
        return torch.device("cuda")
    if choice in {"auto", "mps"} and has_mps:
        return torch.device("mps")
    return torch.device("cpu")
