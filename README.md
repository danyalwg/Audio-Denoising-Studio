# Repository: audio-denoise-anc-studio

# README.md

> **Audio Denoise + Real-time ANC Studio**  
> A polished desktop application for **audio file denoising**, **deep analysis with side-by-side plots**, and **real-time microphone enhancement to speakers**.  
> Built in **Python** (no virtual environments required), using **PyQt5, QDarkStyle, Matplotlib, NumPy/SciPy/librosa, sounddevice**, and **DeepFilterNet** for AI denoising.

---

## Table of Contents

- [Why This Project](#why-this-project)
- [Key Capabilities](#key-capabilities)
- [What You Get (At a Glance)](#what-you-get-at-a-glance)
- [Install & Run — No Environments](#install--run--no-environments)
  - [Linux (python3)](#linux-python3)
  - [Windows (python)](#windows-python)
  - [Raspberry Pi (python3)](#raspberry-pi-python3)
- [Directory Structure](#directory-structure)
- [App Walkthrough](#app-walkthrough)
  - [Home](#home)
  - [Denoise](#denoise)
  - [Analysis (two columns) + Combined Metrics](#analysis-two-columns--combined-metrics)
  - [Live ANC (Realtime Mic → Denoise → Speakers)](#live-anc-realtime-mic--denoise--speakers)
- [Under the Hood — Concepts & Methods](#under-the-hood--concepts--methods)
  - [Robust Audio I/O](#robust-audio-io)
  - [DSP Denoising (Single Smart Pipeline)](#dsp-denoising-single-smart-pipeline)
  - [AI Denoising with DeepFilterNet](#ai-denoising-with-deepfilternet)
  - [Signal Analysis & Metrics](#signal-analysis--metrics)
  - [Realtime Enhancement Architecture](#realtime-enhancement-architecture)
- [Performance, Latency & Quality](#performance-latency--quality)
- [Troubleshooting (Fast Fixes)](#troubleshooting-fast-fixes)
- [Security & Safety Notes](#security--safety-notes)
- [Publish to GitHub](#publish-to-github)
- [Roadmap](#roadmap)
- [License & Credits](#license--credits)

---

## Why This Project

Professionals and students alike often need **both**:
1) **Off-line cleanup** of recordings (lectures, interviews, labs), and  
2) **On-line, realtime enhancement** for live demos, calls, and experiments.

This project **combines both worlds** into a single, **client-friendly studio app**:
- Click-simple denoise (DSP & AI)
- Engineering-grade plots and metrics to **prove** improvement
- Headphone-friendly, low-latency **realtime enhancement**

All with a **clear, modern UI**, and **no virtual environments** required.

---

## Key Capabilities

- **One-button DSP denoise** tuned to be effective yet conservative (minimal artifacts).
- **AI denoise (DeepFilterNet)** for tough backgrounds; automatic 48 kHz handling.
- **Side-by-side analysis** (A vs B): Time, Frequency (FFT magnitude), and Welch **PSD**.
- **Combined metrics**:  
  **Blind SNR(A)**, **Blind SNR(B)**, **Pearson r**, **Cross-correlation** plot with lag.
- **Realtime “ANC” style enhancement**: Mic → Enhance → Speakers (use headphones).
- **Play from UI**: audition your original / DSP / AI results.
- **Dark, spacious UI** (PyQt5 + QDarkStyle), optimized for clarity and accessibility.
- **Robust media support** via soundfile + librosa + FFmpeg fallback.

---

## What You Get (At a Glance)

- A self-contained Python application (no conda/venv required).
- Clean repository layout.
- Clear instructions for **Linux**, **Windows**, and **Raspberry Pi**.
- Extensible modules (swap in another model, tweak DSP, add metrics).

---

## Install & Run — No Environments

> You asked: **no conda, no venv**. The commands below install system-wide (or user-local) using `pip`/`pip3`.  
> **FFmpeg** is required for MP3/M4A. Verify with `ffmpeg -version`.

### Linux (python3)

1) **System packages**

```bash
sudo apt update
sudo apt install -y python3 python3-pip ffmpeg libsndfile1 libportaudio2
```

2) **Clone & install Python deps**

```bash
git clone https://github.com/<your-org>/audio-denoise-anc-studio.git
cd audio-denoise-anc-studio
pip3 install -r requirements.txt
# Optional: GPU acceleration (pick CUDA wheel matching your system)
# pip3 install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

3) **Run the app**

```bash
python3 main.py
```

---

### Windows (python)

1) **Install Python** (from python.org). During install, check “**Add Python to PATH**”.

2) **Install FFmpeg** (manual, no Chocolatey):
   - Download a **static build** for Windows (e.g., from the official site / gyan.dev builds).
   - Unzip to e.g. `C:\ffmpeg`.
   - Add `C:\ffmpeg\bin` to your **PATH** (System Properties → Environment Variables).
   - Close & reopen terminal, verify: `ffmpeg -version`.

3) **Clone & install**

```batch
git clone https://github.com/<your-org>/audio-denoise-anc-studio.git
cd audio-denoise-anc-studio
pip install -r requirements.txt
REM Optional: install CUDA-enabled Torch for your GPU if desired:
REM pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

4) **Run**

```batch
python main.py
```

---

### Raspberry Pi (python3)

> CPU-only is fine. Use **headphones** to avoid feedback.

1) **System packages**

```bash
sudo apt update
sudo apt install -y python3 python3-pip ffmpeg libsndfile1 libportaudio2
```

2) **Clone & install**

```bash
git clone https://github.com/<your-org>/audio-denoise-anc-studio.git
cd audio-denoise-anc-studio
pip3 install -r requirements.txt
# If Torch default fails on ARM, use CPU wheels:
# pip3 install --index-url https://download.pytorch.org/whl/cpu torch torchaudio
```

3) **Run**

```bash
python3 main.py
```

---

## Directory Structure

```
audio-denoise-anc-studio/
├─ main.py
├─ requirements.txt
├─ audio_files/
│  ├─ input_original/          # put your source audio here (wav/mp3/m4a/...)
│  ├─ output_ai/               # AI-denoised files
│  ├─ output_dsp/              # DSP-denoised files
│  └─ output_comparisons/      # any exports created by the UI
└─ src/
   ├─ gui_interface.py         # PyQt5 UI (Home, Denoise, Analysis, Live ANC)
   ├─ file_io_manager.py       # robust load/save (soundfile/librosa/FFmpeg fallback)
   ├─ dsp_denoising.py         # single smart DSP pipeline (+ normalization)
   ├─ ai_denoising.py          # DeepFilterNet wrapper (function API)
   ├─ anc_realtime.py          # mic→enhance→speakers using sounddevice duplex stream
   ├─ audio_analysis.py        # FFT, Welch PSD, envelopes, utils
   ├─ audio_visualization.py   # plotting primitives (time, magnitude, PSD, xcorr)
   ├─ audio_metrics.py         # Blind SNR(A/B), Pearson r, SI-SDR (optional), etc.
   └─ utils_common.py          # mono mixdown, normalization, safety helpers
```

---

## App Walkthrough

### Home
- **Devices**: dropdowns for **Microphone** and **Speakers** (detected through PortAudio).  
  Tip: for ANC, choose a real mic and **headphones** as output.
- **File**: select a file to preview/denoise/analyze.

### Denoise
- **DSP Denoise** — one button, tuned:  
  - *Force mono* → stable processing.  
  - *Normalize output* → consistent loudness.  
  Output saved to `audio_files/output_dsp/...`.
- **AI Denoise (DeepFilterNet)** — powerful neural denoising:  
  Output saved to `audio_files/output_ai/...`.
- **Play** buttons allow quick auditioning of original, DSP, AI.

### Analysis (two columns) + Combined Metrics
- **Left column (A)**: typically the **original**.
- **Right column (B)**: processed (DSP or AI).
- For **each**:  
  **Time Domain**, **Frequency Domain** (FFT magnitude), **Power Spectral Density** (Welch).
- **Combined Metrics**:  
  - **Blind SNR(A)** and **Blind SNR(B)** (no clean reference needed).  
  - **Pearson r** (A vs B).  
  - **Cross-correlation** plot vs **lag** (alignment & similarity).

### Live ANC (Realtime Mic → Denoise → Speakers)
- Choose **Mic** and **Speakers**.
- Press **Start**: frames flow mic → resample to 48 kHz → **DeepFilterNet** → resample back → speakers.  
  - **Latency target** ≈ 10 ms (blocksize 480 ` 48 kHz).  
  - Falls back to **passthrough** on any backend error (no sudden silence).
- Press **Stop** to end stream.  
  Tip: Use **headphones** to avoid echo/feedback.

---

## Under the Hood — Concepts & Methods

### Robust Audio I/O
- We try **soundfile** first (great for `.wav`, `.flac`).
- For compressed formats (`.mp3`, `.m4a`, `.aac`), we fall back to **librosa/audioread**, which uses **FFmpeg** under the hood.
- All audio is handled as **float32** arrays; channel handling is explicit (mono mixdown optional).

### DSP Denoising (Single Smart Pipeline)
Goals: **steady-noise reduction** without speech destruction or “musical noise”.

1) **Pre-mix & level**  
   - Optional **mono** mixdown for stability.  
   - Keep headroom; normalize **after** reconstruction.

2) **STFT**  
   - Hann window, overlap (e.g., 50–75%), frame size chosen sensibly per sample rate.

3) **Noise Floor Estimation**  
   - Robust low-percentile statistics across frames to estimate background spectrum.  
   - Slowly updated floor avoids “pumping”.

4) **Attenuation** *(conservative)*  
   - **Wiener-like** smoothing (suppresses low-SNR regions).  
   - **Spectral subtraction** with **flooring** and **temporal smoothing** (suppresses hiss/hum while avoiding musical noise).

5) **ISTFT & Post**  
   - Reconstruct; **loudness-safe normalization** to a controlled peak/RMS range.

**Why one button?**  
For real-world users, tuning dozens of sliders is counter-productive. Internally we still use sensible heuristics so results are reliable across files.

### AI Denoising with DeepFilterNet
- DFNet expects **48 kHz**; we upsample/downsample with high-quality **polyphase** resampling.
- **Function API** used:
  ```python
  from df.enhance import enhance
  y = enhance(x_48k, samplerate=48_000)
  ```
- On GPUs (desktop), Torch selects CUDA if your installed wheel supports it; on CPU (Pi/low-spec PCs) it still runs in real time with modest block sizes.

### Signal Analysis & Metrics

- **FFT Magnitude Spectrum**  
  ```math
  X[k] = \sum_{n=0}^{N-1} x[n] e^{-j 2 \pi k n / N},\quad |X[k]| \;\text{shown in dB scale}
  ```

- **Welch PSD**  
  Averages periodograms of overlapping windowed segments → **low-variance** PSD estimate (dB/Hz).

- **Blind SNR (A/B)**  
  Without a clean reference, estimate a **noise floor** (robust low percentile of short-time energy or spectral power), and compare to signal spread:
  ```math
  \mathrm{SNR}_{blind} \approx 10 \log_{10} \frac{\sigma^2_{\text{signal}}}{\sigma^2_{\text{floor}}}
  ```
  This tracks improvement even when “clean” ground truth is unavailable.

- **Pearson Correlation (A vs B)**  
  ```math
  r = \frac{\sum_i (A_i-\bar A)(B_i-\bar B)}{\sqrt{\sum_i (A_i-\bar A)^2}\sqrt{\sum_i (B_i-\bar B)^2}}
  ```

- **Cross-correlation (A vs B)**  
  Normalized similarity as a function of **lag**; the peak indicates best alignment and similarity strength.

### Realtime Enhancement Architecture

```
Mic ──► [Resample→48k] ──► [DeepFilterNet] ──► [Resample→Device SR] ──► Speakers
         (mono)              (float32)                  (contiguous frames)
```

- Implemented in a **single duplex callback** for low latency.  
- **Graceful fallback**: any AI failure → passthrough (your output never dies).  
- **Headphones** recommended to avoid loopback howl; this is **enhancement**, not room-level anti-phase cancellation.

---

## Performance, Latency & Quality

- **Best quality**: process at **48 kHz** (native for DFNet).
- **Latency**: `blocksize = 480` samples ` 48 kHz ≈ **10 ms**; reduce for lower latency if CPU allows.
- **CPU/GPU**:  
  - Desktop w/ CUDA Torch → **GPU** acceleration.  
  - Raspberry Pi / low-end PCs → **CPU** real-time with small blocks and mono.
- **Artifacts**:  
  - If DSP leaves faint residuals or adds “musical noise”, try **AI**.  
  - If AI slightly colors voice, enable/disable any post-filters as needed (UI option).

---

## Troubleshooting (Fast Fixes)

- **“Format not recognised”** or **“.m4a/.mp3 won’t load”**  
  Install **FFmpeg**, ensure it’s on PATH. Verify `ffmpeg -version`.

- **DeepFilterNet not found / error**  
  ```bash
  pip install deep-filter torch torchaudio
  ```
  Make sure Torch/Torchaudio versions match (CPU or CUDA).

- **“function object has no attribute 'enhance'”**  
  We use **function API** `df.enhance.enhance(x, samplerate=48000)` correctly in the code. Ensure you’re on the **updated repo**.

- **Crackles or silence in ANC**  
  - Use **headphones**.  
  - Set SR to **48 kHz**, `blocksize` ≈ **480**.  
  - Close other apps that may lock the device.  
  - If a device exposes 44.1 kHz only, the app resamples automatically.

- **MP3/M4A load still fails**  
  Some Windows setups need a terminal restart after changing PATH. Confirm `ffmpeg -version` prints a version.

---

## Security & Safety Notes

- Realtime enhancement can be loud if levels are misconfigured; **start with low volume**.  
- Respect **copyright** and **consent** when processing third-party recordings.  
- This app is for **academic/engineering** use; always test in your environment before demos.

---

## Publish to GitHub

1) **Initialize & commit**

```bash
git init
git add .
git commit -m "Initial commit: Audio Denoise + Real-time ANC Studio"
```

2) **Create the remote repo** (on GitHub UI) with the name:

**`audio-denoise-anc-studio`**

3) **Add remote & push**

```bash
git branch -M main
git remote add origin https://github.com/<your-org>/audio-denoise-anc-studio.git
git push -u origin main
```

---

## Roadmap

- Record-to-file (WAV) directly from the app.
- Batch folder processing (background queue).
- Extra metrics (e.g., voiced/unvoiced SNR, spectral flatness maps).
- One-click export of analysis figures to `reports/`.

---

## License & Credits

- Code in this repository: **MIT** (change as required for your client).  
- **DeepFilterNet**, **Torch**, **librosa**, **soundfile/sndfile**, **sounddevice/PortAudio**, **Matplotlib**, **SciPy** are credited to their respective authors and licenses.

---

## requirements.txt (no versions)

> You requested **no version pins**:

```
PyQt5
QDarkStyle
matplotlib
numpy
scipy
librosa
soundfile
pydub
sounddevice
deep-filter
torch
torchaudio
```
