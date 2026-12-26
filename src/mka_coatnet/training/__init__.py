"""Training engine: stratified splits, AMP, checkpointing, resume and evaluation export."""

from .trainer import (
    FitResult,
    amp_supported,
    evaluate_and_export,
    fit,
    load_checkpoint,
    run_slug,
)

__all__ = [
    "FitResult",
    "amp_supported",
    "evaluate_and_export",
    "fit",
    "load_checkpoint",
    "run_slug",
]
