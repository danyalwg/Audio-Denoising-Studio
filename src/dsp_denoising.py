# src/dsp_denoising.py
# High-quality, single-button DSP denoiser with low artifacts.
# - Log-MMSE (Ephraim–Malah) estimator (decision-directed a-priori SNR)
# - Robust per-bin noise PSD via time smoothing + low-percentile statistics
# - Mild 2D gain smoothing + gain floor to suppress musical noise
# - Pre-emphasis / de-emphasis & DC removal for clarity
#
# API stays the same: dsp_enhance_auto(y, sr) -> mono float32 in [-1, 1]

from __future__ import annotations
import numpy as np
import librosa
import scipy.signal as sp
from scipy.special import expi

_EPS = 1e-12

def _to_mono_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1, dtype=np.float32)
    elif y.ndim > 2:
        y = y.reshape(-1).astype(np.float32)
    y = y - np.mean(y)  # DC remove
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    return y

def _pre_emphasis(y: np.ndarray, pre: float = 0.95) -> np.ndarray:
    if y.size == 0: return y.astype(np.float32)
    return sp.lfilter([1.0, -pre], [1.0], y).astype(np.float32, copy=False)

def _de_emphasis(y: np.ndarray, pre: float = 0.95) -> np.ndarray:
    if y.size == 0: return y.astype(np.float32)
    out = np.empty_like(y, dtype=np.float32)
    acc = 0.0
    for i in range(y.size):
        acc = y[i] + pre * acc
        out[i] = acc
    return out

def _next_pow2(n: int) -> int:
    p = 1
    while p < n: p <<= 1
    return p

def _time_smooth(mat: np.ndarray, k: int = 5) -> np.ndarray:
    """1D moving average over time axis (axis=1)."""
    if k <= 1: return mat
    kernel = np.ones((1, k), dtype=np.float32) / float(k)
    return sp.convolve2d(mat, kernel, mode="same", boundary="symm").astype(np.float32)

def _box2d_smooth(mat: np.ndarray, kh: int = 3, kw: int = 3) -> np.ndarray:
    """Simple 2D mean filter."""
    kh = max(1, int(kh)); kw = max(1, int(kw))
    ker = np.ones((kh, kw), dtype=np.float32) / float(kh * kw)
    return sp.convolve2d(mat, ker, mode="same", boundary="symm").astype(np.float32)

def _logmmse_gain(post_snr: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """
    Log-MMSE gain for amplitude spectrum.
    post_snr = |Y|^2 / λd ; xi = a-priori SNR.
    G = (xi/(1+xi)) * exp(0.5 * E1(v)), with v = post_snr * xi / (1+xi), E1(v) = -Ei(-v).
    """
    xi = np.maximum(xi, 0.0)
    v = post_snr * xi / (1.0 + xi + _EPS)
    v = np.clip(v, 1e-9, 1e3)
    E1 = -expi(-v)  # E1(v)
    G = (xi / (1.0 + xi + _EPS)) * np.exp(0.5 * E1)
    return np.clip(G.astype(np.float32), 0.0, 1.0)

def dsp_enhance_auto(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Log-MMSE denoiser (low-artifact). Returns mono float32 in [-1, 1].
    No GUI params needed; conservative defaults tuned for speech.
    """
    y = _to_mono_1d(y)
    if y.size < 128:  # trivially small
        return y.astype(np.float32)

    # Frame sizing ~20 ms with 50% overlap (auto from sr)
    frame_len = max(128, int(round(sr * 0.020)))
    n_fft = _next_pow2(frame_len)
    hop = n_fft // 2

    # Pre-emphasis helps HF SNR & intelligibility
    pre = 0.95
    y_pre = _pre_emphasis(y, pre=pre)

    # STFT
    S = librosa.stft(y_pre, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                     window="hann", center=True, pad_mode="reflect")
    mag = np.abs(S).astype(np.float32)
    pow_spec = (mag ** 2).astype(np.float32)   # [F, T]

    # Noise PSD: smooth in time then low-percentile per bin (robust)
    pow_smooth = _time_smooth(pow_spec, k=5)
    noise_psd = np.percentile(pow_smooth, 15.0, axis=1).astype(np.float32)  # [F]
    noise_psd = sp.medfilt(np.maximum(noise_psd, 1e-10), kernel_size=5).astype(np.float32)

    # Decision-directed loop
    alpha_dd = 0.98          # a-priori smoothing
    g_floor  = 0.06          # gain floor (lower -> cleaner but risk of musical noise)
    F, T = pow_spec.shape
    G_all = np.zeros_like(pow_spec, dtype=np.float32)
    xi_prev = np.ones(F, dtype=np.float32) * 1.0
    G_prev2 = np.ones(F, dtype=np.float32) * 1.0  # previous gain^2 proxy for DD

    N = noise_psd[:, None]  # [F,1] for broadcasting
    for t in range(T):
        Y2 = pow_spec[:, t] + _EPS
        post = Y2 / (N[:, 0] + _EPS)  # posteriori SNR γ
        # decision-directed a-priori SNR
        xi = alpha_dd * G_prev2 * np.maximum(post, 0.0) + (1.0 - alpha_dd) * np.maximum(post - 1.0, 0.0)
        xi = np.maximum(xi, 0.0)
        # log-MMSE gain
        G = _logmmse_gain(post, xi)
        # floor & mild frequency smoothing per frame
        G = np.maximum(G, g_floor)
        G = sp.medfilt(G, kernel_size=3).astype(np.float32)

        G_all[:, t] = G
        # update DD state
        G_prev2 = (G * G).astype(np.float32)
        xi_prev = xi

    # 2D post-smoothing of gains to reduce isolated tones
    G_all = _box2d_smooth(G_all, kh=3, kw=3)
    G_all = np.clip(G_all, g_floor, 1.0).astype(np.float32)

    # Reconstruct
    S_hat = (G_all * S).astype(np.complex64)
    y_hat_pre = librosa.istft(S_hat, hop_length=hop, win_length=n_fft, window="hann", length=y_pre.size)

    # De-emphasis & safety
    y_hat = _de_emphasis(y_hat_pre.astype(np.float32), pre=pre)
    if not np.isfinite(y_hat).any() or y_hat.size == 0:
        y_hat = y.astype(np.float32)

    # Gentle peak protection
    peak = float(np.max(np.abs(y_hat)) + 1e-9)
    if peak > 1.0:
        y_hat = (y_hat / peak).astype(np.float32)
    else:
        y_hat = y_hat.astype(np.float32)

    return np.clip(y_hat, -1.0, 1.0)
