# src/anc_realtime.py
import numpy as np

try:
    import sounddevice as sd
    HAS_SD = True
except Exception:
    sd = None
    HAS_SD = False

from scipy.signal import resample_poly

# --- DeepFilterNet: use function API (deep-filter==1.0.1) ---
try:
    from df.enhance import enhance as df_enhance_func  # <- this is a FUNCTION
    HAS_DF = True
except Exception:
    df_enhance_func = None
    HAS_DF = False


def list_devices():
    """Return (inputs, outputs) lists of (index, name, channels)."""
    if not HAS_SD:
        return [], []
    ins, outs = [], []
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) > 0:
            ins.append((idx, dev["name"], dev["max_input_channels"]))
        if dev.get("max_output_channels", 0) > 0:
            outs.append((idx, dev["name"], dev["max_output_channels"]))
    return ins, outs


def _to_mono_1d(x):
    """(n,) or (n, ch) -> mono (n,) float32."""
    if x is None:
        return None
    x = np.asarray(x)
    if x.ndim == 2:
        x = np.mean(x, axis=1)
    return x.astype(np.float32, copy=False)


def _df_enhance_block(chunk, sr_in):
    """
    Enhance one block with DeepFilterNet function API.
    Always runs the model at 48 kHz; resamples back to sr_in on return.
    """
    if not HAS_DF:
        raise RuntimeError("DeepFilterNet not available. pip3 install deep-filter torch torchaudio")

    x = _to_mono_1d(chunk)
    if x is None or x.size == 0:
        return x

    sr_in = int(sr_in)
    if sr_in != 48000:
        # Up to 48 kHz for model
        x48 = resample_poly(x, 48000, sr_in).astype(np.float32, copy=False)
        y48 = df_enhance_func(x48, samplerate=48000)  # CORRECT usage: call the function
        y48 = np.asarray(y48, dtype=np.float32, copy=False)
        # Back to device rate
        y = resample_poly(y48, sr_in, 48000).astype(np.float32, copy=False)
    else:
        y = df_enhance_func(x, samplerate=48000)
        y = np.asarray(y, dtype=np.float32, copy=False)

    # Guarantee contiguous (sounddevice prefers it)
    return np.ascontiguousarray(y, dtype=np.float32)


class LiveANC:
    """
    Mic → DFNet enhance → Speakers in one low-latency callback.
    """
    def __init__(self):
        self.stream = None
        self.status = "idle"

    def start(self, samplerate=48000, blocksize=480, mic_device=None, spk_device=None, backend="auto"):
        if not HAS_SD:
            raise RuntimeError("sounddevice not installed. pip3 install sounddevice")

        # One duplex stream for lowest latency
        def _callback(indata, outdata, frames, time, status):
            try:
                if status:
                    # Non-fatal driver underruns/overruns etc.
                    pass
                # indata: (frames, in_channels); we process mono
                xin = indata[:, 0] if indata.ndim == 2 else indata.reshape(-1)
                # Enhance
                try:
                    y = _df_enhance_block(xin, sr)
                except Exception:
                    # Any AI error -> passthrough (never go silent)
                    y = np.asarray(xin, dtype=np.float32, copy=False)

                # Write to all output channels
                if outdata.ndim == 2:
                    ch = outdata.shape[1]
                    outdata[:, :] = y[:frames].reshape(-1, 1)
                    if ch > 1:
                        outdata[:, 1:] = outdata[:, :1]
                else:
                    outdata[:] = y[:frames]
            except Exception:
                # Absolute fallback: passthrough
                if outdata.ndim == 2:
                    outdata[:, :] = indata[:, :1]
                else:
                    outdata[:] = indata.reshape(-1)

        sr = int(samplerate)
        self.stream = sd.Stream(
            samplerate=sr,
            blocksize=int(blocksize),
            dtype="float32",
            channels=1,               # mono processing
            latency="low",
            device=(mic_device, spk_device),
            callback=_callback,
        )
        self.stream.start()
        self.status = f"running @ {sr} Hz, block {blocksize}"

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.stream = None
                self.status = "idle"
