"""Exact paper Table 5 Mel-spectrogram pipeline with an optional on-disk cache.

Steps per clip (all computed per sample, so no statistics leak between train and validation):

1. Load audio (``soundfile``; ``scipy`` fallback), average channels to mono, and resample to
   44,100 Hz only when the file differs.
2. Power Mel-spectrogram: Hamming window, ``n_fft = win_length = 2048``, ``hop_length = 512``,
   128 Mel bands over 0-8000 Hz (torchaudio defaults otherwise: HTK Mel scale, centered frames).
3. Log (dB) scaling with ``AmplitudeToDB(stype="power")`` (numerical floor ``amin = 1e-10``).
4. Per-sample mean-variance standardization ``(x - mean) / (std + 1e-6)``.

Output tensors have shape ``(1, n_mels, frames)``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torchaudio

from ..config import FeatureConfig
from ..utils.io import ensure_dir, stable_hash


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as float32 ``(frames, channels)`` using soundfile, then scipy."""
    try:
        import soundfile as sf

        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        return data, int(sample_rate)
    except Exception as sf_error:  # noqa: BLE001 - fall back to scipy for any decoder failure
        try:
            from scipy.io import wavfile

            sample_rate, raw = wavfile.read(str(path))
        except Exception as scipy_error:
            raise RuntimeError(
                f"Could not read {path}: soundfile error: {sf_error}; scipy error: {scipy_error}"
            ) from scipy_error
        samples = np.asarray(raw)
        if samples.dtype == np.uint8:
            data = (samples.astype(np.float32) - 128.0) / 128.0
        elif samples.dtype.kind == "i":
            data = samples.astype(np.float32) / float(-np.iinfo(samples.dtype).min)
        else:
            data = samples.astype(np.float32)
        if data.ndim == 1:
            data = data[:, None]
        return data, int(sample_rate)


def load_audio(
    path: str | Path, target_sample_rate: int = 44_100, mono: bool = True
) -> torch.Tensor:
    """Load a clip as a float32 tensor ``(channels, samples)`` at ``target_sample_rate``.

    Stereo (or multi-channel) audio is averaged to mono when ``mono`` is True. Resampling is
    applied only if the file's rate differs from the target.
    """
    data, sample_rate = _read_wav(Path(path))
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    if mono:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
    return waveform.to(torch.float32)


class MelCache:
    """Hash-keyed on-disk cache of normalized Mel-spectrograms (``.pt`` files).

    The key combines the (portable, relative) clip path, the file size, and the Table 5
    configuration fingerprint, so changing any transform setting or editing a clip yields a new
    entry automatically.
    """

    def __init__(self, cache_dir: str | Path, fingerprint: str) -> None:
        self.directory = ensure_dir(Path(cache_dir) / fingerprint)
        self.fingerprint = fingerprint
        self.hits = 0
        self.misses = 0

    def _path_for(self, key_path: str, file_size: int) -> Path:
        digest = stable_hash({"path": key_path, "size": file_size, "cfg": self.fingerprint}, 40)
        return self.directory / digest[:2] / f"{digest}.pt"

    def get(self, key_path: str, file_size: int) -> torch.Tensor | None:
        """Return a cached tensor or ``None`` (corrupt entries are treated as misses)."""
        entry = self._path_for(key_path, file_size)
        if entry.is_file():
            try:
                tensor = torch.load(entry, map_location="cpu", weights_only=True)
            except Exception:  # noqa: BLE001 - corrupt cache entry, recompute
                self.misses += 1
                return None
            self.hits += 1
            return tensor
        self.misses += 1
        return None

    def put(self, key_path: str, file_size: int, tensor: torch.Tensor) -> None:
        """Atomically store a tensor."""
        entry = self._path_for(key_path, file_size)
        ensure_dir(entry.parent)
        fd, tmp_name = tempfile.mkstemp(dir=entry.parent, suffix=".tmp")
        os.close(fd)
        try:
            torch.save(tensor, tmp_name)
            os.replace(tmp_name, entry)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


class MelFeatureExtractor:
    """Compute paper Table 5 Mel-spectrograms from files or waveforms."""

    def __init__(self, config: FeatureConfig, cache_dir: str | Path | None = None) -> None:
        if config.window.lower() != "hamming":
            raise ValueError(f"Only the Hamming window from Table 5 is supported: {config.window}")
        if config.scaling != "log_db":
            raise ValueError(f"Only log (dB) scaling from Table 5 is supported: {config.scaling}")
        if config.normalization != "per_sample_mean_variance":
            raise ValueError(f"Unsupported normalization: {config.normalization}")
        self.config = config
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            win_length=config.win_length,
            hop_length=config.hop_length,
            f_min=config.f_min,
            f_max=config.f_max,
            n_mels=config.n_mels,
            window_fn=torch.hamming_window,
            power=2.0,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=config.top_db)
        self.cache = MelCache(cache_dir, config.fingerprint()) if cache_dir else None

    @torch.no_grad()
    def from_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert a mono waveform ``(1, samples)`` (already at the target rate) to features."""
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        power_mel = self.mel(waveform)
        db = self.to_db(power_mel.clamp_min(self.config.db_amin))
        normalized = (db - db.mean()) / (db.std() + self.config.norm_eps)
        return normalized.to(torch.float32)

    def from_file(self, path: str | Path, key_path: str | None = None) -> torch.Tensor:
        """Extract features for a clip, using the on-disk cache when configured.

        Args:
            path: Audio file path.
            key_path: Portable identifier for the cache key (for example the path relative to
                the dataset root). Defaults to the path as given.
        """
        file_path = Path(path)
        if self.cache is not None:
            size = file_path.stat().st_size
            key = key_path if key_path is not None else file_path.as_posix()
            cached = self.cache.get(key, size)
            if cached is not None:
                return cached
        waveform = load_audio(file_path, self.config.sample_rate, self.config.mono)
        features = self.from_waveform(waveform)
        if self.cache is not None:
            self.cache.put(key, size, features)
        return features
