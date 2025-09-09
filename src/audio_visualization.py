# src/audio_visualization.py
# Visualization helpers used across the app.
# - Single-signal: plot_waveforms, plot_spectrum, plot_psd, plot_spectrogram
# - Two-signal: plot_time_two, plot_spectrum_two, plot_psd_two, plot_correlation
# Pure matplotlib on provided axes (no seaborn).

from __future__ import annotations
import numpy as np
import matplotlib.ticker as mtick

_EPS = 1e-20

def _ensure_mono_f32(y):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1, dtype=np.float32)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

# ---------------- Single-signal plots ----------------

def plot_waveforms(ax, y, env, sr):
    """Time series with optional envelope."""
    y = _ensure_mono_f32(y)
    t = np.arange(y.size, dtype=np.float32) / float(sr)
    ax.plot(t, y, linewidth=0.8, alpha=0.9, label="signal")
    if env is not None and env.size > 0:
        te = t[:env.size]
        ax.plot(te, env, linewidth=1.0, alpha=0.9, label="envelope")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right")

def plot_spectrum(ax, freqs, mag, logx=True):
    """Magnitude spectrum."""
    freqs = np.asarray(freqs); mag = np.asarray(mag)
    ax.plot(freqs, mag, linewidth=0.9)
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mtick.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("Magnitude")
    ax.grid(True, which="both", alpha=0.25)

def plot_psd(ax, f, pxx):
    """PSD in dB/Hz with log frequency axis."""
    f = np.asarray(f); pxx = np.asarray(pxx)
    ax.semilogx(f, 10.0 * np.log10(np.maximum(pxx, _EPS)), linewidth=0.9)
    ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("PSD [dB/Hz]")
    ax.grid(True, which="both", alpha=0.25)

def plot_spectrogram(ax, y, sr, n_fft=None, hop=None):
    """
    STFT spectrogram in dB (no librosa.display dependency).
    Returns the image handle for optional colorbar outside.
    """
    import librosa
    y = _ensure_mono_f32(y)
    if y.size == 0:
        ax.text(0.5, 0.5, "Empty signal", ha="center", va="center"); ax.axis("off"); return None

    if n_fft is None:
        n_fft = max(256, int(round(sr * 0.02)))  # ~20 ms
        # next power of two
        p = 1
        while p < n_fft: p <<= 1
        n_fft = p
    if hop is None:
        hop = n_fft // 2

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=n_fft, window="hann"))
    S_db = 20.0 * np.log10(S + _EPS)

    T = y.size / float(sr)
    freqs = np.linspace(0.0, sr / 2.0, S_db.shape[0])
    times = np.linspace(0.0, T, S_db.shape[1])

    im = ax.imshow(S_db, origin="lower", aspect="auto",
                   extent=[times[0], times[-1], freqs[0], freqs[-1]])
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Frequency [Hz]")
    ax.grid(False)
    return im

# ---------------- Two-signal overlays (used in some views) ----------------

def plot_time_two(ax, y_a, y_b, sr):
    y_a = _ensure_mono_f32(y_a); y_b = _ensure_mono_f32(y_b)
    L = min(y_a.size, y_b.size)
    y_a, y_b = y_a[:L], y_b[:L]
    t = np.arange(L, dtype=np.float32) / float(sr)
    ax.plot(t, y_a, linewidth=0.8, label="A")
    ax.plot(t, y_b, linewidth=0.8, label="B", alpha=0.85)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25); ax.legend(loc="upper right")

def plot_spectrum_two(ax, freqs_a, mag_a, freqs_b, mag_b):
    ax.plot(freqs_a, mag_a, linewidth=0.9, label="A")
    ax.plot(freqs_b, mag_b, linewidth=0.9, label="B", alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("Magnitude")
    ax.grid(True, which="both", alpha=0.25); ax.legend(loc="upper right")

def plot_psd_two(ax, f_a, pxx_a, f_b, pxx_b):
    ax.semilogx(f_a, 10.0 * np.log10(np.maximum(pxx_a, _EPS)), linewidth=0.9, label="A")
    ax.semilogx(f_b, 10.0 * np.log10(np.maximum(pxx_b, _EPS)), linewidth=0.9, label="B", alpha=0.85)
    ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("PSD [dB/Hz]")
    ax.grid(True, which="both", alpha=0.25); ax.legend(loc="upper right")

def plot_correlation(ax, lags, xcorr, sr):
    lags = np.asarray(lags); xcorr = np.asarray(xcorr)
    ax.plot(lags / float(sr), xcorr, linewidth=1.0)
    ax.axvline(0.0, color="k", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("Lag [s]"); ax.set_ylabel("Normalized cross-corr")
    ax.grid(True, alpha=0.25)
