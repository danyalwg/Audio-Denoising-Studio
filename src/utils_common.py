# src/utils_common.py
# Common utility functions shared across the project

import os
import numpy as np


def ensure_dirs(path: str) -> None:
    """
    Ensure that the given path (directory) exists.
    Creates it if missing.
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def to_mono_if_requested(y: np.ndarray) -> np.ndarray:
    """
    Convert multi-channel audio to mono by averaging channels.
    """
    if y is None:
        return y
    y = np.asarray(y)
    if y.ndim == 1:
        return y
    # (n, ch) format assumed
    return np.mean(y, axis=1).astype(np.float32, copy=False)


def normalize_audio(y: np.ndarray) -> np.ndarray:
    """
    Normalize audio to peak 1.0 (preserve sign).
    """
    if y is None:
        return y
    y = np.asarray(y, dtype=np.float32)
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y


def rms_level(y: np.ndarray) -> float:
    """
    Compute RMS level of audio (float).
    """
    y = np.asarray(y, dtype=np.float32)
    return float(np.sqrt(np.mean(np.square(y))))


def dbfs(y: np.ndarray) -> float:
    """
    Compute dBFS (decibels relative to full scale).
    """
    rms = rms_level(y)
    if rms <= 1e-12:
        return -120.0
    return 20 * np.log10(rms)


def log_msg(msg: str) -> None:
    """
    Simple console logger with prefix.
    """
    print(f"[AudioApp] {msg}")
