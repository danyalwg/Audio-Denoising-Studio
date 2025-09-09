# src/ai_denoising.py
import os
import sys
import uuid
import time
import shutil
import tempfile
import subprocess
from typing import Optional

import numpy as np
import soundfile as sf
import librosa

DF_MODELS = ["DeepFilterNet3", "DeepFilterNet2", "DeepFilterNet"]  # try in this order


def _guard_audio(y: np.ndarray):
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        # mix to mono for DF
        y = np.mean(y, axis=0).astype(np.float32)
    if y.size == 0 or not np.isfinite(y).any():
        raise ValueError("Input audio is empty or non-finite.")
    # avoid NaNs/Infs
    y[~np.isfinite(y)] = 0.0
    return y


def _save_temp_wav_48k(y: np.ndarray, sr: int) -> str:
    y = _guard_audio(y)
    if sr != 48000:
        y = librosa.resample(y, orig_sr=sr, target_sr=48000).astype(np.float32)
    path = os.path.join(tempfile.gettempdir(), f"df_in_{uuid.uuid4().hex}.wav")
    sf.write(path, y, 48000, subtype="PCM_16")
    return path


def _pick_newest_wav(out_dir: str, not_before: float) -> Optional[str]:
    newest = None
    newest_mtime = -1.0
    for root, _, files in os.walk(out_dir):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            full = os.path.join(root, f)
            try:
                m = os.path.getmtime(full)
            except OSError:
                continue
            if m >= not_before - 0.25 and m > newest_mtime:
                newest = full
                newest_mtime = m
    return newest


def _run_df_cli(in_wav: str, out_dir: str, use_postfilter: bool) -> str:
    """
    Call: python -m df.enhance [--pf] [--output-dir OUT] [-m MODEL] noisy.wav
    Returns the path to the produced wav inside out_dir.
    """
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    base = [sys.executable, "-m", "df.enhance", "--output-dir", out_dir, "--log-level", "error"]
    if use_postfilter:
        base.append("--pf")

    # Try with several model names; last attempt: no -m (defaults).
    variants = [base + ["-m", m, in_wav] for m in DF_MODELS] + [base + [in_wav]]
    last_err = ""

    for cmd in variants:
        try:
            cp = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ},  # change to {"DF_DEVICE":"cpu", **os.environ} to force CPU
                timeout=300,
                check=False,
            )
            if cp.returncode == 0:
                out_wav = _pick_newest_wav(out_dir, t0)
                if out_wav and os.path.isfile(out_wav):
                    return out_wav
            # keep diagnostics
            last_err = (cp.stderr or cp.stdout or "").strip()
        except Exception as e:
            last_err = str(e)

    raise RuntimeError(last_err or "DeepFilterNet CLI failed without diagnostics.")


def ai_denoise_deepfilternet(y: np.ndarray, sr: int, use_postfilter: bool = False) -> np.ndarray:
    """
    Denoise with DeepFilterNet through its official CLI (df.enhance).
      - Input: arbitrary sr; internally upsampled/mixed to 48 kHz mono for DF.
      - Output: returned at the original sr.
    """
    in_wav = _save_temp_wav_48k(y, sr)
    out_dir = os.path.join(tempfile.gettempdir(), f"df_out_{uuid.uuid4().hex}")

    try:
        out_wav = _run_df_cli(in_wav, out_dir, use_postfilter)
        y48, sr48 = sf.read(out_wav, dtype="float32", always_2d=False)
        if sr48 != 48000:
            y48 = librosa.resample(y48, orig_sr=sr48, target_sr=48000).astype(np.float32)
        y_out = librosa.resample(y48, orig_sr=48000, target_sr=sr).astype(np.float32) if sr != 48000 else y48
        return y_out
    finally:
        # best-effort cleanup
        try:
            os.remove(in_wav)
        except Exception:
            pass
        try:
            shutil.rmtree(out_dir, ignore_errors=True)
        except Exception:
            pass
