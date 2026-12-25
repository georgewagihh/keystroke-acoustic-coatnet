"""Central configuration for the MKA CoAtNet reproduction.

Configuration is built from three layers (highest priority first):

1. Explicit overrides (for example CLI flags), given as dotted keys such as ``"train.epochs"``.
2. Environment variables ``MKA_DATA_DIR``, ``MKA_CACHE_DIR`` and ``MKA_OUTPUT_DIR``.
3. A YAML file (default: ``configs/default.yaml``) on top of the dataclass defaults.

No local paths are hardcoded anywhere in the package.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .utils.io import stable_hash

# --------------------------------------------------------------------------------------
# Dataset and paper constants
# --------------------------------------------------------------------------------------

DATASET_ID = "bpt2hvf8n3"
DATASET_VERSION = 4
DATASET_DOI = "10.17632/bpt2hvf8n3.4"
DATASET_URL = f"https://data.mendeley.com/datasets/{DATASET_ID}/{DATASET_VERSION}"

PLATFORMS: tuple[str, ...] = ("HP", "Lenovo", "MSI", "Mac", "Zoom", "Messenger", "All Platforms")

# Paper Table 2 (MKA V3 baseline); "All Platforms" is "up to 73" combined classes.
PAPER_CLASS_COUNTS: dict[str, int] = {
    "HP": 71,
    "Lenovo": 70,
    "MSI": 70,
    "Mac": 61,
    "Zoom": 70,
    "Messenger": 70,
    "All Platforms": 73,
}
PAPER_V3_TOTAL_SAMPLES = 2472

# Parameters of the fixed part of the Table 3 model: Conv2d (320) + BatchNorm2d (64)
# + 2-layer TransformerEncoder with d_model=32, nhead=8, dim_feedforward=2048 (275,008).
EXPECTED_PARAMS_FIXED = 320 + 64 + 275_008


def expected_param_count(num_classes: int) -> int:
    """Return the trainable parameter count of the Table 3 model.

    The classifier is ``Linear(32, num_classes)`` which adds ``32 * C + C = 33 * C`` parameters.
    For C=71 this is 277,735; for C=70, 277,702; for C=61, 277,405.
    """
    if num_classes < 1:
        raise ValueError("num_classes must be >= 1")
    return EXPECTED_PARAMS_FIXED + 33 * num_classes


_PLATFORM_KEYS = {re.sub(r"[^a-z0-9]", "", p.lower()): p for p in PLATFORMS}
# MKA V4 stores the aggregated set in a folder called "All Dataset".
_PLATFORM_KEYS.update(
    {"alldataset": "All Platforms", "alldatasets": "All Platforms", "all": "All Platforms"}
)
_PLATFORM_PREFIXES = ("mkadatasets", "mkadataset", "mka")


def normalize_platform_name(name: str) -> str | None:
    """Map a folder or file label (for example ``"all_platforms"``) to a canonical platform.

    Matching ignores case, spaces, underscores and hyphens, and tolerates an ``MKA datasets``
    prefix. Returns ``None`` when the name is not a known platform.
    """
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    if key in _PLATFORM_KEYS:
        return _PLATFORM_KEYS[key]
    for prefix in _PLATFORM_PREFIXES:
        if key.startswith(prefix) and key[len(prefix):] in _PLATFORM_KEYS:
            return _PLATFORM_KEYS[key[len(prefix):]]
    return None


# --------------------------------------------------------------------------------------
# Config dataclasses
# --------------------------------------------------------------------------------------


class ConfigError(ValueError):
    """Raised for invalid or incomplete configuration."""


@dataclass
class DataConfig:
    """Dataset location and split settings."""

    data_dir: str | None = None
    cache_dir: str | None = None
    platform: str = "HP"
    val_fraction: float = 0.2
    num_workers: int = 2


@dataclass
class FeatureConfig:
    """Mel-spectrogram settings from paper Table 5."""

    sample_rate: int = 44_100
    window: str = "hamming"
    win_length: int = 2048
    hop_length: int = 512
    n_fft: int = 2048
    n_mels: int = 128
    f_min: float = 0.0
    f_max: float = 8000.0
    scaling: str = "log_db"
    db_amin: float = 1e-10
    top_db: float | None = None
    normalization: str = "per_sample_mean_variance"
    norm_eps: float = 1e-6
    mono: bool = True

    def fingerprint(self) -> str:
        """Return a stable hash of every Table 5 setting (used to key the Mel cache)."""
        return stable_hash(asdict(self))


@dataclass
class ModelConfig:
    """Hybrid CoAtNet settings from paper Table 3 / Fig. 2."""

    conv_channels: int = 32
    d_model: int = 32
    nhead: int = 8
    dim_feedforward: int = 2048
    num_layers: int = 2
    dropout: float = 0.1
    freq_pool: str = "mean"


@dataclass
class TrainConfig:
    """Optimization and checkpointing settings (paper Sections 3.2 and 4)."""

    epochs: int = 600
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    amp: bool = True
    checkpoint_every: int = 10
    selection_metric: str = "val_macro_f1"
    smoke_epochs: int = 2
    smoke_max_samples: int = 64
    output_dir: str = "runs"


@dataclass
class Config:
    """Root configuration object."""

    seed: int = 42
    deterministic: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested dictionary (JSON/YAML serializable)."""
        return asdict(self)

    def fingerprint(self) -> str:
        """Return a stable hash of the full configuration."""
        return stable_hash(self.to_dict())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> Config:
        """Build a ``Config`` from a nested mapping, rejecting unknown keys."""
        data = dict(raw or {})
        sections: dict[str, Any] = {
            "data": DataConfig,
            "features": FeatureConfig,
            "model": ModelConfig,
            "train": TrainConfig,
        }
        kwargs: dict[str, Any] = {}
        for name, section_cls in sections.items():
            kwargs[name] = _build(section_cls, data.pop(name, None), name)
        defaults = cls()
        for key in ("seed", "deterministic"):
            if key in data:
                kwargs[key] = _coerce(data.pop(key), getattr(defaults, key))
        if data:
            raise ConfigError(f"Unknown top-level config key(s): {sorted(data)}")
        return cls(**kwargs)


def _coerce(value: Any, default: Any) -> Any:
    """Coerce a loaded value to the type of its dataclass default."""
    if default is None or value is None:
        return value
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    return value


def _build(section_cls: Any, raw: Any, section: str) -> Any:
    """Instantiate one config section dataclass from a mapping."""
    if raw is None:
        return section_cls()
    if not isinstance(raw, Mapping):
        raise ConfigError(f"Config section '{section}' must be a mapping, got {type(raw).__name__}")
    known = {f.name for f in fields(section_cls)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"Unknown key(s) in config section '{section}': {sorted(unknown)}")
    defaults = section_cls()
    kwargs = {key: _coerce(value, getattr(defaults, key)) for key, value in raw.items()}
    return section_cls(**kwargs)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
PAPER_BENCHMARKS_PATH = Path(__file__).resolve().parents[2] / "configs" / "paper_benchmarks.json"

_ENV_OVERRIDES = {
    "MKA_DATA_DIR": ("data", "data_dir"),
    "MKA_CACHE_DIR": ("data", "cache_dir"),
    "MKA_OUTPUT_DIR": ("train", "output_dir"),
}


def _set_dotted(raw: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    node = raw
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot override '{dotted_key}': '{part}' is not a section")
        node = child
    node[parts[-1]] = value


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load configuration from YAML, environment variables and explicit overrides.

    Args:
        path: YAML file. ``None`` uses ``configs/default.yaml`` when it exists, otherwise
            the built-in defaults.
        overrides: Dotted-key overrides such as ``{"train.epochs": 5, "data.platform": "MSI"}``.
            Entries whose value is ``None`` are ignored so unset CLI flags can be passed as-is.
    """
    raw: dict[str, Any] = {}
    config_path = Path(path).expanduser() if path else DEFAULT_CONFIG_PATH
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"Config file {config_path} must contain a mapping at top level")
        raw = loaded
    elif path:
        raise ConfigError(f"Config file not found: {config_path}")

    for env_name, (section, key) in _ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            _set_dotted(raw, f"{section}.{key}", value)

    for dotted_key, value in (overrides or {}).items():
        if value is not None:
            _set_dotted(raw, dotted_key, value)

    return Config.from_dict(raw)


def resolve_data_dir(config: Config) -> Path:
    """Return the configured MKA root directory or raise a helpful error."""
    if not config.data.data_dir:
        raise ConfigError(
            "No dataset directory configured. Pass --data-dir, set the MKA_DATA_DIR "
            "environment variable, or set data.data_dir in your YAML config."
        )
    return Path(config.data.data_dir).expanduser()


def dump_config(config: Config) -> str:
    """Serialize a configuration to YAML text."""
    return yaml.safe_dump(config.to_dict(), sort_keys=False)
