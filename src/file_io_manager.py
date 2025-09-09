# src/file_io_manager.py
# Robust I/O: soundfile -> librosa -> pydub -> ffprobe/ffmpeg (CLI)
# Always returns float32 in [-1,1]; preserves channels when possible.

import os
import subprocess
import shutil
import numpy as np
import warnings
import soundfile as sf
from scipy.signal import resample_poly

# ---------- FFmpeg path wiring (Windows-friendly) ----------
def _setup_ffmpeg_paths():
    ffmpeg = shutil.which("ffmpeg") or ""
    ffprobe = shutil.which("ffprobe") or ""

    # Common Windows install locations
    guesses = [
        r"C:\ffmpeg\bin",
        r"C:\Program Files\ffmpeg\bin",
        r"C:\Program Files (x86)\ffmpeg\bin",
        r"C:\Tools\ffmpeg\bin",
    ]
    for g in guesses:
        if not ffmpeg:
            cand = os.path.join(g, "ffmpeg.exe")
            if os.path.isfile(cand): ffmpeg = cand
        if not ffprobe:
            cand = os.path.join(g, "ffprobe.exe")
            if os.path.isfile(cand): ffprobe = cand

    # Env overrides
    ffmpeg = os.environ.get("FFMPEG_BIN", ffmpeg)
    ffprobe = os.environ.get("FFPROBE_BIN", ffprobe)
    return ffmpeg, ffprobe

_FFMPEG_BIN, _FFPROBE_BIN = _setup_ffmpeg_paths()

# ---------- optional fallbacks ----------
try:
    import librosa
    _HAS_LIBROSA = True
except Exception:
    _HAS_LIBROSA = False

try:
    from pydub import AudioSegment
    _HAS_PYDUB = True
    if _FFMPEG_BIN:  # wire explicit converter if found
        AudioSegment.converter = _FFMPEG_BIN
    if _FFPROBE_BIN:
        AudioSegment.ffprobe = _FFPROBE_BIN
except Exception:
    _HAS_PYDUB = False


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)


def _to_float32(y: np.ndarray) -> np.ndarray:
    return y.astype(np.float32, copy=False)


def _maybe_resample(y: np.ndarray, sr: int, target_sr: int):
    if not target_sr or target_sr == sr:
        return y, sr
    from math import gcd
    g = gcd(sr, target_sr)
    up = target_sr // g
    down = sr // g
    if y.ndim == 1:
        z = resample_poly(y, up, down)
    else:
        z = np.vstack([resample_poly(y[:, ch], up, down) for ch in range(y.shape[1])]).T
    return _to_float32(z), target_sr


# ----------------------- Backends -----------------------

def _load_with_soundfile(path: str):
    y, sr = sf.read(path, always_2d=False, dtype="float32")
    return y, int(sr)


def _load_with_librosa(path: str):
    warnings.filterwarnings("ignore", category=FutureWarning)
    y, sr = librosa.load(path, sr=None, mono=False)
    if isinstance(y, np.ndarray) and y.ndim == 2:
        y = y.T  # librosa returns (ch, n)
    return _to_float32(np.asarray(y)), int(sr)


def _load_with_pydub(path: str):
    seg = AudioSegment.from_file(path)  # FFmpeg-based
    sr = int(seg.frame_rate); ch = int(seg.channels); sw = int(seg.sample_width)
    raw = seg.raw_data
    if sw == 1:
        # 8-bit unsigned -> signed 16
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128).astype(np.int16)
    elif sw == 2:
        data = np.frombuffer(raw, dtype=np.int16)
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32)
    else:
        data = np.frombuffer(raw, dtype=np.int16)

    if ch > 1:
        data = data.reshape(-1, ch)
    else:
        data = data.reshape(-1)

    if data.dtype == np.int32:
        y = data / 2147483648.0
    else:
        y = data / 32768.0
    return _to_float32(y), sr


def _probe_with_ffprobe(path: str):
    """Return (sr, ch) using ffprobe; fall back to (48000,1) if unknown."""
    if not _FFPROBE_BIN:
        return 48000, 1
    cmd = [
        _FFPROBE_BIN, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels",
        "-of", "default=nokey=1:noprint_wrappers=1", path
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        lines = out.decode("utf-8", errors="ignore").strip().splitlines()
        sr = int(lines[0]) if lines else 48000
        ch = int(lines[1]) if len(lines) > 1 else 1
        return sr, ch if ch > 0 else 1
    except Exception:
        return 48000, 1


def _load_with_ffmpeg_cli(path: str):
    """
    Final hammer: use ffmpeg CLI to decode to raw float32 PCM.
    Preserves channels when possible.
    """
    sr, ch = _probe_with_ffprobe(path)
    if not _FFMPEG_BIN:
        raise RuntimeError("ffmpeg not found (set FFMPEG_BIN or install).")

    cmd = [
        _FFMPEG_BIN, "-v", "error", "-i", path,
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(ch), "-ar", str(sr),
        "pipe:1"
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg decode failed: {e.output.decode(errors='ignore')}")

    arr = np.frombuffer(raw, dtype=np.float32)
    if ch > 1:
        if arr.size % ch != 0:
            # If frame count isn't divisible, truncate safely
            arr = arr[: arr.size - (arr.size % ch)]
        arr = arr.reshape(-1, ch)
    return _to_float32(arr), sr


# ----------------------- Public API -----------------------

def load_audio_file(path: str, target_sr: int = None, mono: bool = False, dtype: str = "float32"):
    """
    Load audio robustly. Order:
      soundfile -> librosa -> pydub -> ffmpeg CLI.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Audio file not found: {path}")

    attempts = []
    for loader, name in (
        (_load_with_soundfile, "soundfile"),
        (_load_with_librosa if _HAS_LIBROSA else None, "librosa"),
        (_load_with_pydub if _HAS_PYDUB else None, "pydub"),
        (_load_with_ffmpeg_cli, "ffmpeg-cli"),
    ):
        if loader is None:
            attempts.append(f"{name}: not available"); continue
        try:
            y, sr = loader(path)
            break
        except Exception as e:
            attempts.append(f"{name}: {e}")
            y, sr = None, None
    else:
        hint = "Install FFmpeg (winget install Gyan.FFmpeg) and restart." if os.name == "nt" else "Install ffmpeg via your package manager."
        raise RuntimeError("Failed to load audio with all backends.\n" + "\n".join(attempts) + f"\nTip: {hint}")

    y = np.asarray(y)
    if y.ndim > 2:  # collapse multichannel >2
        y = y.reshape(y.shape[0], -1)

    # Optional mono
    if mono:
        if y.ndim == 2:
            y = y.mean(axis=1, dtype=np.float32)
        else:
            y = y.astype(np.float32, copy=False)

    # Optional resample
    y, sr = _maybe_resample(y, sr, target_sr) if target_sr else (y, sr)

    # Cast dtype
    if dtype == "float32":
        y = _to_float32(y)
    elif dtype == "float64":
        y = y.astype(np.float64, copy=False)
    elif dtype in ("int16", "int32"):
        yf = np.clip(_to_float32(y), -1.0, 1.0)
        y = (yf * (32767.0 if dtype == "int16" else 2147483647.0)).astype(dtype)
    else:
        y = _to_float32(y)

    return y, int(sr)


def save_audio_file(path: str, y: np.ndarray, sr: int, subtype: str = "PCM_16", ensure_dir: bool = True) -> None:
    if y is None or y.size == 0:
        raise ValueError("Audio buffer is empty or invalid.")
    if ensure_dir:
        _ensure_parent_dir(path)
    y = np.nan_to_num(np.asarray(y), nan=0.0, posinf=0.0, neginf=0.0)
    if np.issubdtype(y.dtype, np.floating) and subtype.startswith("PCM"):
        y = np.clip(y, -1.0, 1.0)
    sf.write(path, y, sr, subtype=subtype)


def suggest_output_path(base_name: str, out_dir: str, tag: str, ext: str = ".wav", include_timestamp: bool = True) -> str:
    from datetime import datetime
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") if include_timestamp else ""
    parts = [base_name, tag, ts] if ts else [base_name, tag]
    fname = "_".join([p for p in parts if p]).strip("_") + ext
    return os.path.join(out_dir, fname)
