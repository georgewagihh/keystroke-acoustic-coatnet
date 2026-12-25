"""Dynamic time-axis padding and batching (paper Table 4: pad sequence + custom collate)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass
class Batch:
    """A padded mini-batch.

    Attributes:
        inputs: ``(B, 1, n_mels, T_max)`` zero-padded Mel-spectrograms.
        lengths: ``(B,)`` true number of time frames of each clip.
        padding_mask: ``(B, T_max)`` boolean, ``True`` at padded frames.
        labels: ``(B,)`` integer class indices.
        paths: Source file paths (for debugging and error analysis).
    """

    inputs: torch.Tensor
    lengths: torch.Tensor
    padding_mask: torch.Tensor
    labels: torch.Tensor
    paths: list[str]

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Batch:
        """Return a copy with all tensors moved to ``device``."""
        return Batch(
            inputs=self.inputs.to(device, non_blocking=non_blocking),
            lengths=self.lengths.to(device, non_blocking=non_blocking),
            padding_mask=self.padding_mask.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
            paths=self.paths,
        )

    def pin_memory(self) -> Batch:
        """Support ``DataLoader(pin_memory=True)``."""
        return Batch(
            inputs=self.inputs.pin_memory(),
            lengths=self.lengths.pin_memory(),
            padding_mask=self.padding_mask.pin_memory(),
            labels=self.labels.pin_memory(),
            paths=self.paths,
        )

    def __len__(self) -> int:
        return int(self.labels.shape[0])


def pad_sequence(features: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-pad ``(1, n_mels, T_i)`` tensors along time to a common length.

    Zero equals the per-sample mean after standardization, so padding is neutral.

    Returns:
        ``(padded, lengths)`` with ``padded`` of shape ``(B, 1, n_mels, T_max)``.
    """
    if not features:
        raise ValueError("Cannot pad an empty batch")
    lengths = torch.tensor([int(f.shape[-1]) for f in features], dtype=torch.long)
    max_len = int(lengths.max())
    first = features[0]
    padded = first.new_zeros((len(features), *first.shape[:-1], max_len))
    for index, tensor in enumerate(features):
        padded[index, ..., : tensor.shape[-1]] = tensor
    return padded, lengths


def time_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Boolean mask ``(B, max_len)`` that is ``True`` where the frame index >= length."""
    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return positions >= lengths.unsqueeze(1)


def pooled_padding_mask(lengths: torch.Tensor, factor: int, pooled_len: int) -> torch.Tensor:
    """Padding mask after the time axis is downsampled by ``factor`` (e.g. 2 for MaxPool 2x2).

    A pooled frame is valid when at least one of its source frames is valid, and every clip
    keeps at least one valid frame.
    """
    pooled_lengths = torch.clamp((lengths + factor - 1) // factor, min=1, max=pooled_len)
    return time_padding_mask(pooled_lengths, pooled_len)


def custom_collate_fn(items: Sequence[tuple[torch.Tensor, int, str]]) -> Batch:
    """Collate ``(features, label, path)`` items into a padded ``Batch``."""
    features = [item[0] for item in items]
    padded, lengths = pad_sequence(features)
    return Batch(
        inputs=padded,
        lengths=lengths,
        padding_mask=time_padding_mask(lengths, padded.shape[-1]),
        labels=torch.tensor([int(item[1]) for item in items], dtype=torch.long),
        paths=[str(item[2]) for item in items],
    )
