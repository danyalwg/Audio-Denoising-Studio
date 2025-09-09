# src/audio_analysis.py
from __future__ import annotations
import numpy as np
from scipy import signal as sp

_EPS = 1e-20

def _mono_f32(y):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1, dtype=np.float32)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

def compute_waveform_envelope(y, sr=None, win_ms=10.0):
    """Simple moving-RMS envelope (independent of sr; used elsewhere in app)."""
    x = _mono_f32(y)
    if x.size == 0:
        return np.array([], dtype=np.float32)
    win = max(8, int(round((sr or 16000) * (win_ms / 1000.0))))
    win = min(win, max(8, x.size))
    env = np.sqrt(sp.convolve(x * x, np.ones(win, dtype=np.float32) / float(win), mode="same"))
    return env.astype(np.float32)

def compute_spectrum_fft(y, sr, n_fft=None):
    """
    Return (freqs, magnitude_dB). Uses next power-of-two FFT <= 16384,
    safe on very short signals.
    """
    x = _mono_f32(y)
    n = x.size
    if n == 0:
        return np.array([0.0]), np.array([0.0])
    if n_fft is None:
        n_fft = min(16384, 1 << int(np.floor(np.log2(max(256, n)))))
    win = np.hanning(min(n_fft, n)).astype(np.float32)
    if n < win.size:
        win = np.hanning(n).astype(np.float32)
    X = np.fft.rfft(x[:win.size] * win, n=win.size)
    mag = 20.0 * np.log10(np.abs(X) + _EPS)
    freqs = np.fft.rfftfreq(win.size, d=1.0 / float(sr))
    return freqs.astype(np.float32), mag.astype(np.float32)

def compute_psd_welch(y, sr, nperseg=None):
    """
    Welch PSD with sensible defaults:
      - nperseg = clamp(256 .. 4096) but <= len(y)
      - no zero-only output on short signals
    Returns (freqs, psd_linear).
    """
    x = _mono_f32(y)
    n = x.size
    if n == 0:
        return np.array([1.0]), np.array([_EPS])
    if nperseg is None:
        nperseg = min(4096, max(256, int(round(sr * 0.04))))  # ~40 ms
    nperseg = min(nperseg, max(64, n))  # never > len(x)
    noverlap = int(nperseg * 0.5)
    f, pxx = sp.welch(x, fs=sr, nperseg=nperseg, noverlap=noverlap, scaling="density", detrend=False)
    pxx = np.maximum(pxx.astype(np.float32), _EPS)
    return f.astype(np.float32), pxx
