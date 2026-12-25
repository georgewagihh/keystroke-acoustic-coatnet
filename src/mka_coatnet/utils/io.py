"""File I/O helpers: safe JSON/NumPy persistence, stable hashing and formatting."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


class _JsonEncoder(json.JSONEncoder):
    """JSON encoder that understands NumPy scalars/arrays and ``Path`` objects."""

    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if needed and return it as a ``Path``."""
    directory = Path(path).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    """Atomically write ``obj`` as UTF-8 JSON and return the destination path."""
    destination = Path(path).expanduser()
    ensure_dir(destination.parent)
    fd, tmp_name = tempfile.mkstemp(dir=destination.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=indent, cls=_JsonEncoder, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, destination)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return destination


def load_json(path: str | Path) -> Any:
    """Load a UTF-8 JSON file."""
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_npy(array: np.ndarray, path: str | Path) -> Path:
    """Save an array to ``.npy`` (parent directories are created)."""
    destination = Path(path).expanduser()
    ensure_dir(destination.parent)
    with destination.open("wb") as handle:
        np.save(handle, np.asarray(array), allow_pickle=False)
    return destination


def load_npy(path: str | Path, mmap: bool = False) -> np.ndarray:
    """Load a ``.npy`` file, optionally memory-mapped."""
    return np.load(Path(path).expanduser(), allow_pickle=False, mmap_mode="r" if mmap else None)


def stable_hash(obj: Any, length: int = 16) -> str:
    """Return a short, order-independent SHA-256 hex digest of a JSON-serializable object."""
    payload = json.dumps(obj, sort_keys=True, cls=_JsonEncoder, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the full SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human_bytes(num_bytes: float) -> str:
    """Format a byte count, for example ``1536`` -> ``'1.5 KB'``."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"
