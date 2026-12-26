"""PyTorch dataset, stratified 80:20 split and DataLoader factories for MKA clips."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..config import FeatureConfig
from ..utils.seed import make_generator, seed_worker
from .collate import custom_collate_fn
from .features import MelFeatureExtractor
from .parser import DatasetCatalog, Sample


def _key_path(path: Path, root: Path | None) -> str:
    """Portable cache key: the path relative to the dataset root when possible."""
    if root is not None:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            pass
    return path.as_posix()


class MKAKeystrokeDataset(Dataset):
    """Keystroke clips as ``(mel, label_index, path)`` items.

    Each item is computed independently (per-sample normalization), so no dataset-level
    statistics exist that could leak between the training and validation splits.
    """

    def __init__(
        self,
        samples: Sequence[Sample],
        class_to_idx: Mapping[str, int],
        extractor: MelFeatureExtractor,
        root: Path | None = None,
        features: Sequence[torch.Tensor] | None = None,
    ) -> None:
        if features is not None and len(features) != len(samples):
            raise ValueError("features must have one tensor per sample")
        self.samples = list(samples)
        self.class_to_idx = dict(class_to_idx)
        self.extractor = extractor
        self.root = root
        self._features = list(features) if features is not None else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        sample = self.samples[index]
        if self._features is not None:
            features = self._features[index]
        else:
            features = self.extractor.from_file(sample.path, _key_path(sample.path, self.root))
        return features, self.class_to_idx[sample.label], str(sample.path)

    @property
    def labels(self) -> list[int]:
        """Class indices of all samples (no audio is loaded)."""
        return [self.class_to_idx[s.label] for s in self.samples]


def build_class_index(samples: Sequence[Sample]) -> dict[str, int]:
    """Deterministic ``label -> index`` mapping (case-insensitive sort, then exact label)."""
    labels = sorted({s.label for s in samples}, key=lambda x: (x.casefold(), x))
    return {label: index for index, label in enumerate(labels)}


def smoke_subset(samples: Sequence[Sample], max_samples: int, per_class: int = 4) -> list[Sample]:
    """Deterministic tiny subset for ``--smoke-test``: ``per_class`` clips for the first classes."""
    if max_samples < 2 * per_class:
        raise ValueError("max_samples must allow at least two classes")
    index = build_class_index(samples)
    wanted = max_samples // per_class
    chosen_classes = list(index)[:wanted]
    subset: list[Sample] = []
    for label in chosen_classes:
        subset.extend([s for s in samples if s.label == label][:per_class])
    return subset


def stratified_split(
    labels: Sequence[int], val_fraction: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/validation index split (paper: 80:20).

    Classes with a single clip are kept in the training set. The validation size is raised to
    the number of classes when ``val_fraction`` alone would be too small for stratification
    (scikit-learn requires at least one validation clip per class).

    Returns:
        Sorted ``(train_indices, val_indices)``.
    """
    y = np.asarray(labels)
    if y.size == 0:
        raise ValueError("No samples to split")
    counts = np.bincount(y)
    singleton_classes = set(np.flatnonzero(counts == 1).tolist())
    is_single = np.array([int(c) in singleton_classes for c in y], dtype=bool)
    forced_train = np.flatnonzero(is_single).astype(np.int64)
    candidates = np.flatnonzero(~is_single).astype(np.int64)
    if candidates.size == 0:
        raise ValueError("Every class has a single clip; stratified splitting is impossible")
    n_classes = len(np.unique(y[candidates]))
    n_val = max(int(round(val_fraction * len(y))), n_classes)
    if n_val > candidates.size - n_classes:
        raise ValueError(
            f"Too few clips ({candidates.size}) for {n_classes} classes with a validation "
            f"set of {n_val}; lower the class count or add samples."
        )
    train_idx, val_idx = train_test_split(
        candidates,
        test_size=n_val,
        stratify=y[candidates],
        random_state=seed,
        shuffle=True,
    )
    train_all = np.sort(np.concatenate([train_idx, forced_train]))
    return train_all.astype(np.int64), np.sort(val_idx).astype(np.int64)


@dataclass
class PlatformData:
    """Datasets and metadata for one platform."""

    platform: str
    class_to_idx: dict[str, int]
    train: MKAKeystrokeDataset
    val: MKAKeystrokeDataset
    full: MKAKeystrokeDataset
    train_indices: np.ndarray
    val_indices: np.ndarray

    @property
    def idx_to_class(self) -> dict[int, str]:
        return {index: label for label, index in self.class_to_idx.items()}

    @property
    def num_classes(self) -> int:
        return len(self.class_to_idx)


def build_platform_data(
    catalog: DatasetCatalog,
    platform: str,
    features: FeatureConfig,
    val_fraction: float = 0.2,
    seed: int = 42,
    cache_dir: str | Path | None = None,
    max_samples: int | None = None,
    preload: bool = False,
    progress: bool = False,
) -> PlatformData:
    """Create the stratified train/validation/full datasets for one platform.

    Args:
        catalog: Result of ``parse_dataset``.
        platform: Platform name (aliases such as ``"All Dataset"`` are accepted).
        features: Table 5 feature configuration.
        val_fraction: Validation fraction (paper: 0.2).
        seed: Seed of the deterministic split.
        cache_dir: Optional Mel-spectrogram cache directory.
        max_samples: If given, use the deterministic smoke-test subset of this size.
        preload: Compute every Mel-spectrogram once and keep it in RAM (a few dozen MB per
            platform); this removes all per-epoch audio/disk work.
        progress: Show a progress bar while preloading.
    """
    platform_catalog = catalog.get(platform)
    samples = platform_catalog.samples
    if max_samples is not None:
        samples = smoke_subset(samples, max_samples)
    class_to_idx = build_class_index(samples)
    labels = [class_to_idx[s.label] for s in samples]
    train_idx, val_idx = stratified_split(labels, val_fraction, seed)
    extractor = MelFeatureExtractor(features, cache_dir)

    features: list[torch.Tensor] | None = None
    if preload:
        features = [
            extractor.from_file(s.path, _key_path(s.path, catalog.root))
            for s in tqdm(samples, desc=f"Mel features ({platform_catalog.platform})",
                          disable=not progress, leave=False)
        ]

    def make(indices: Sequence[int]) -> MKAKeystrokeDataset:
        return MKAKeystrokeDataset(
            [samples[i] for i in indices],
            class_to_idx,
            extractor,
            root=catalog.root,
            features=[features[i] for i in indices] if features is not None else None,
        )

    return PlatformData(
        platform=platform_catalog.platform,
        class_to_idx=class_to_idx,
        train=make(train_idx),
        val=make(val_idx),
        full=make(range(len(samples))),
        train_indices=train_idx,
        val_indices=val_idx,
    )


def build_dataloaders(
    data: PlatformData,
    batch_size: int = 16,
    num_workers: int = 2,
    seed: int = 42,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Return ``(train_loader, val_loader)``.

    Fixes the paper's Table 4 typo: the training loader uses ``train_dataset`` with
    ``shuffle=True``; the validation loader uses ``val_dataset`` with ``shuffle=False``.
    """
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "collate_fn": custom_collate_fn,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker if num_workers > 0 else None,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        data.train, shuffle=True, generator=make_generator(seed), **common
    )
    val_loader = DataLoader(data.val, shuffle=False, **common)
    return train_loader, val_loader


def build_eval_loader(dataset: Dataset, batch_size: int = 16, num_workers: int = 0) -> DataLoader:
    """Deterministic, unshuffled loader for evaluation."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=custom_collate_fn,
    )
