# src/audio_metrics.py
import numpy as np

_EPS = 1e-12

def _to_mono_f32(y):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1, dtype=np.float32)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

def _match_lengths(a, b):
    L = min(a.size, b.size)
    return a[:L], b[:L]

def compute_snr_db(ref, est):
    """SNR(ref -> est)."""
    ref = _to_mono_f32(ref); est = _to_mono_f32(est)
    ref, est = _match_lengths(ref, est)
    err = ref - est
    p_sig = float(np.mean(ref * ref) + _EPS)
    p_err = float(np.mean(err * err) + _EPS)
    return 10.0 * np.log10(p_sig / p_err)

def compute_snr_both(a, b):
    """Return dict with SNR A→B and B→A."""
    a = _to_mono_f32(a); b = _to_mono_f32(b)
    a, b = _match_lengths(a, b)
    return {
        "a_to_b": compute_snr_db(a, b),
        "b_to_a": compute_snr_db(b, a),
    }

def compute_snr_blind(y, frame_len=1024, hop=512, noise_percentile=15.0):
    """
    Estimate per-file SNR without a clean reference:
    - Short-time frame powers
    - Noise floor = low-percentile of frame powers
    - SNR = (total_power - noise_floor) / noise_floor
    """
    x = _to_mono_f32(y)
    if x.size < frame_len:
        p = float(np.mean(x*x) + _EPS)
        return 0.0 if p <= 0 else 10.0 * np.log10(p / (0.1 * p + _EPS))
    # frame powers
    n = x.size
    idx = np.arange(0, n - frame_len + 1, hop, dtype=np.int32)
    if idx.size == 0:
        idx = np.array([0], dtype=np.int32)
    powers = []
    for i in idx:
        fr = x[i:i+frame_len]
        powers.append(float(np.mean(fr*fr) + _EPS))
    powers = np.array(powers, dtype=np.float32)
    noise = float(np.percentile(powers, noise_percentile))
    total = float(np.mean(powers))
    noise = max(noise, 1e-10)
    snr_lin = max((total - noise), 1e-12) / noise
    return 10.0 * np.log10(snr_lin + _EPS)

def compute_correlation(a, b):
    """
    Pearson r (zero-lag) and normalized full cross-correlation.
    Returns: r, lags (np.ndarray[int]), xcorr (np.ndarray[float])
    """
    a = _to_mono_f32(a); b = _to_mono_f32(b)
    a, b = _match_lengths(a, b)
    a = a - float(np.mean(a)); b = b - float(np.mean(b))
    sa = float(np.std(a) + _EPS); sb = float(np.std(b) + _EPS)
    r = float(np.mean((a / sa) * (b / sb)))
    xcorr_full = np.correlate(a, b, mode="full")
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b)) + _EPS
    xcorr_norm = (xcorr_full / denom).astype(np.float32)
    lags = np.arange(-a.size + 1, b.size, dtype=np.int32)
    return r, lags, xcorr_norm
