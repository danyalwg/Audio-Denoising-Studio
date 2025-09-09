# src/gui_interface.py
import os
import numpy as np
from datetime import datetime

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QWidget, QMainWindow, QFileDialog, QMessageBox, QTabWidget,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit,
    QCheckBox, QGroupBox, QFormLayout, QAction, QSizePolicy,
    QProgressBar, QComboBox, QGridLayout, QFrame, QScrollArea
)

# --- sounddevice (optional, for device listing & ANC) ---
try:
    import sounddevice as sd
    HAS_SD = True
except Exception:
    sd = None
    HAS_SD = False

# --- Matplotlib (dark theme aligned with QDarkStyle) ---
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib as mpl
import matplotlib.ticker as mtick

FG   = "#E6E6E6"   # text/ticks
EDGE = "#9aa4b2"   # axes/spines
GRID = "#7f8c8d"   # grid

mpl.rcParams.update({
    "figure.facecolor": "none",
    "axes.facecolor":   "none",
    "savefig.facecolor":"none",
    "text.color":       FG,
    "axes.labelcolor":  FG,
    "axes.titlecolor":  FG,
    "xtick.color":      FG,
    "ytick.color":      FG,
    "axes.edgecolor":   EDGE,
    "grid.color":       GRID,
})

# --- Project modules ---
from .file_io_manager import load_audio_file, save_audio_file
from .utils_common import ensure_dirs, to_mono_if_requested, normalize_audio
from .dsp_denoising import dsp_enhance_auto
from .ai_denoising import ai_denoise_deepfilternet
from .anc_realtime import LiveANC, list_devices
from .audio_analysis import compute_spectrum_fft, compute_psd_welch
from .audio_visualization import plot_spectrum, plot_psd
from .audio_metrics import compute_snr_blind, compute_correlation

# ---------------- helpers ----------------
def timestamp():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

def suggest_name(base):
    safe = os.path.splitext(os.path.basename(base))[0]
    return safe if safe else "audio"

def default_dirs(project_root):
    audio_root = os.path.join(project_root, "audio_files")
    return {
        "input":   os.path.join(audio_root, "input_original"),
        "out_dsp": os.path.join(audio_root, "output_dsp"),
        "out_ai":  os.path.join(audio_root, "output_ai"),
        "out_cmp": os.path.join(audio_root, "output_comparisons"),
    }

def _audio_valid(y):
    return (y is not None and np.size(y) > 0 and np.isfinite(y).any()
            and float(np.max(np.abs(y))) > 1e-9)

# ---------------- canvas -----------------
TITLE_SZ = 13
LABEL_SZ = 11

class MplCanvas(FigureCanvas):
    def __init__(self, width=7.0, height=2.8, dpi=110, min_h=220):
        # constrained_layout avoids label overlap; facecolor "none" lets Qt theme show through
        self.fig = Figure(figsize=(width, height), dpi=dpi, constrained_layout=True)
        self.fig.set_facecolor("none")
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(min_h)
        self.updateGeometry()

    def clear(self, msg=None):
        self.fig.clf()
        if msg:
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, msg, ha="center", va="center")
            ax.axis("off")
        self.draw()

    def finalize(self):
        # Harmonize tick density and colors on every axis
        for ax in self.fig.axes:
            ax.tick_params(labelsize=LABEL_SZ, colors=FG)
            ax.xaxis.set_major_locator(mtick.MaxNLocator(6))
            ax.yaxis.set_major_locator(mtick.MaxNLocator(5))
            for spine in ax.spines.values():
                spine.set_color(EDGE)
            ax.grid(True, alpha=0.30, linewidth=0.8)

# --------------- Main Window ---------------
class MainWindow(QMainWindow):
    def __init__(self, project_root=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Audio Denoise App")
        self.resize(1520, 980)
        self.setMinimumSize(1320, 860)

        base_font = QFont(); base_font.setPointSize(12); self.setFont(base_font)
        self.setStyleSheet("""
            QWidget { font-size: 14px; }
            QLineEdit { padding: 8px; }
            QPushButton { padding: 10px 16px; font-weight: 600; }
            QGroupBox { font-weight: 700; margin-top: 12px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QLabel.metric { font-size: 16px; }
            QLabel.metricBig { font-size: 22px; font-weight: 800; }
        """)

        self.project_root = project_root or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.dirs = default_dirs(self.project_root)
        for d in self.dirs.values():
            ensure_dirs(d)

        self.current_path = ""
        self.current_audio = None
        self.current_sr = None
        self.last_dsp_audio = None
        self.last_ai_audio = None
        self.last_dsp_sr = None
        self.last_ai_sr = None

        self.anc = LiveANC()

        self._build_menu()
        self._build_tabs()

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Ready")

    # ---------- menu ----------
    def _build_menu(self):
        m = self.menuBar()
        fm = m.addMenu("&File")
        oa = QAction("Open Audio...", self); oa.triggered.connect(self.action_open_audio); fm.addAction(oa)
        sa = QAction("Export Current...", self); sa.triggered.connect(self.action_export_current); fm.addAction(sa)
        hm = m.addMenu("&Help")
        ab = QAction("About", self); ab.triggered.connect(self._show_about); hm.addAction(ab)

    # ---------- tabs ----------
    def _build_tabs(self):
        self.tabs = QTabWidget(); self.setCentralWidget(self.tabs)
        self.tab_home = QWidget(); self.tabs.addTab(self.tab_home, "Home"); self._init_tab_home()
        self.tab_dnz  = QWidget(); self.tabs.addTab(self.tab_dnz, "Denoise"); self._init_tab_denoise()
        self.tab_ac   = QWidget(); self.tabs.addTab(self.tab_ac, "Analysis & Compare"); self._init_tab_ac()
        self.tab_anc  = QWidget(); self.tabs.addTab(self.tab_anc, "Live ANC"); self._init_tab_anc()

    # ===================== HOME =====================
    def _init_tab_home(self):
        lay = QVBoxLayout(self.tab_home)

        dev_box = QGroupBox("Audio Devices")
        f = QFormLayout(dev_box)
        self.cb_mic = QComboBox(); self.cb_spk = QComboBox()
        btn_refresh = QPushButton("Refresh List"); btn_refresh.clicked.connect(self._refresh_devices)
        f.addRow("Microphone:", self.cb_mic)
        f.addRow("Speaker:", self.cb_spk)
        f.addRow(btn_refresh)
        lay.addWidget(dev_box); self._refresh_devices()

        file_box = QGroupBox("Load File")
        h = QHBoxLayout(file_box)
        self.le_path = QLineEdit(); self.le_path.setPlaceholderText("Open an audio file…")
        btn_browse = QPushButton("Browse"); btn_browse.clicked.connect(self.action_open_audio)
        h.addWidget(QLabel("File:")); h.addWidget(self.le_path); h.addWidget(btn_browse)
        lay.addWidget(file_box)
        lay.addStretch(1)

    def _refresh_devices(self):
        self.cb_mic.clear(); self.cb_spk.clear()
        if not HAS_SD:
            self.cb_mic.addItem("sounddevice not installed"); self.cb_spk.addItem("sounddevice not installed"); return
        ins, outs = list_devices()
        for idx, name, ch in ins:  self.cb_mic.addItem(f"{name} | in:{ch}", userData=idx)
        for idx, name, ch in outs: self.cb_spk.addItem(f"{name} | out:{ch}", userData=idx)

    # ===================== DENOISE =====================
    def _init_tab_denoise(self):
        lay = QVBoxLayout(self.tab_dnz)

        opts = QGroupBox("Options")
        r = QHBoxLayout(opts)
        self.chk_mono = QCheckBox("Force mono"); self.chk_mono.setChecked(True)
        self.chk_norm = QCheckBox("Normalize output"); self.chk_norm.setChecked(True)
        r.addWidget(self.chk_mono); r.addWidget(self.chk_norm); r.addStretch(1)
        lay.addWidget(opts)

        act = QGroupBox("Run")
        h = QHBoxLayout(act)
        b_dsp = QPushButton("▶ Run DSP Denoise")
        b_ai  = QPushButton("▶ Run AI Denoise")
        for b in (b_dsp, b_ai): b.setMinimumHeight(48)
        b_dsp.clicked.connect(self.run_dsp); b_ai.clicked.connect(self.run_ai)
        h.addWidget(b_dsp); h.addWidget(b_ai); h.addStretch(1)
        lay.addWidget(act); lay.addStretch(1)

    def action_open_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Audio", self.dirs["input"],
            "Audio Files (*.wav *.flac *.mp3 *.ogg *.m4a);;All Files (*)"
        )
        if not path:
            return
        try:
            self.current_audio, self.current_sr = load_audio_file(path)
            self.current_audio = np.asarray(self.current_audio, dtype=np.float32)
            if not _audio_valid(self.current_audio):
                raise RuntimeError("Invalid/empty audio.")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))
            return
        self.current_path = path
        self.le_path.setText(path)
        self.statusBar().showMessage("Loaded")

    def action_export_current(self):
        if not _audio_valid(self.current_audio) or self.current_sr is None:
            QMessageBox.warning(self, "No audio", "Nothing to export."); return
        base = suggest_name(self.current_path) if self.current_path else "audio"
        out = os.path.join(self.dirs["out_cmp"], f"{base}_export_{timestamp()}.wav")
        try:
            save_audio_file(out, self.current_audio, self.current_sr)
            QMessageBox.information(self, "Exported", f"Saved: {out}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def run_dsp(self):
        if not _audio_valid(self.current_audio):
            QMessageBox.warning(self, "No input", "Open an audio file first."); return
        y = to_mono_if_requested(self.current_audio) if self.chk_mono.isChecked() else self.current_audio.copy()
        try:
            y = dsp_enhance_auto(y, self.current_sr)
        except Exception as e:
            QMessageBox.critical(self, "DSP Error", str(e)); return
        if self.chk_norm.isChecked():
            y = normalize_audio(y)
        self.last_dsp_audio = y; self.last_dsp_sr = self.current_sr
        base = suggest_name(self.current_path) if self.current_path else "audio"
        out = os.path.join(self.dirs["out_dsp"], f"{base}_denoised_dsp_{timestamp()}.wav")
        try: save_audio_file(out, y, self.current_sr)
        except Exception: pass
        QMessageBox.information(self, "DSP", f"DSP output saved:\n{out}")

    def run_ai(self):
        if not _audio_valid(self.current_audio):
            QMessageBox.warning(self, "No input", "Open an audio file first."); return
        try:
            y = ai_denoise_deepfilternet(self.current_audio, self.current_sr, use_postfilter=True)
        except Exception as e:
            QMessageBox.critical(self, "AI Error", str(e)); return
        self.last_ai_audio = y; self.last_ai_sr = self.current_sr
        base = suggest_name(self.current_path) if self.current_path else "audio"
        out = os.path.join(self.dirs["out_ai"], f"{base}_denoised_ai_{timestamp()}.wav")
        try: save_audio_file(out, y, self.current_sr)
        except Exception: pass
        QMessageBox.information(self, "AI", f"AI output saved:\n{out}")

    # ===================== ANALYSIS & COMPARE =====================
    def _init_tab_ac(self):
        outer = QVBoxLayout(self.tab_ac)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        pane = QWidget(); layout = QVBoxLayout(pane)

        # Selectors
        sel = QGroupBox("Select Files for Analysis")
        f = QFormLayout(sel)
        r1 = QHBoxLayout(); self.le_a = QLineEdit(); ba = QPushButton("Browse"); r1.addWidget(self.le_a); r1.addWidget(ba); ba.clicked.connect(lambda: self._browse_ab(self.le_a))
        r2 = QHBoxLayout(); self.le_b = QLineEdit(); bb = QPushButton("Browse"); r2.addWidget(self.le_b); r2.addWidget(bb); bb.clicked.connect(lambda: self._browse_ab(self.le_b))
        f.addRow("File A (left):", r1); f.addRow("File B (right):", r2)
        self.btn_update_ac = QPushButton("Update Plots  Metrics"); self.btn_update_ac.setMinimumHeight(44); self.btn_update_ac.clicked.connect(self._update_ac)
        layout.addWidget(sel); layout.addWidget(self.btn_update_ac)

        # Two columns (A / B)
        columns = QHBoxLayout()
        left = QGroupBox("A — Individual Analysis"); right = QGroupBox("B — Individual Analysis")
        vl = QVBoxLayout(left); vr = QVBoxLayout(right)

        self.a_time = MplCanvas(min_h=220); self.a_spec = MplCanvas(min_h=220); self.a_psd = MplCanvas(min_h=220)
        self.b_time = MplCanvas(min_h=220); self.b_spec = MplCanvas(min_h=220); self.b_psd = MplCanvas(min_h=220)

        for w in (self.a_time, self.a_spec, self.a_psd): vl.addWidget(w)
        for w in (self.b_time, self.b_spec, self.b_psd): vr.addWidget(w)

        columns.addWidget(left, 1); columns.addWidget(right, 1)
        layout.addLayout(columns)

        # Combined metrics below (scrollable so correlation can be tall)
        comb = QGroupBox("Combined Metrics  Correlation")
        v = QVBoxLayout(comb)

        self.lbl_snr_a  = QLabel("Blind SNR (A): — dB"); self.lbl_snr_a.setProperty("class", "metric")
        self.lbl_snr_b  = QLabel("Blind SNR (B): — dB"); self.lbl_snr_b.setProperty("class", "metric")
        self.lbl_r      = QLabel("Pearson r: —");        self.lbl_r.setProperty("class", "metricBig")

        grid = QGridLayout(); grid.addWidget(self.lbl_snr_a, 0, 0); grid.addWidget(self.lbl_snr_b, 0, 1)
        v.addLayout(grid)

        line = QFrame(); line.setFrameShape(QFrame.HLine); line.setFrameShadow(QFrame.Sunken); v.addWidget(line)

        self.corr_canvas = MplCanvas(width=14, height=4.2, min_h=380)
        v.addWidget(self.lbl_r); v.addWidget(self.corr_canvas)

        layout.addWidget(comb)
        layout.addStretch(1)

        scroll.setWidget(pane)
        outer.addWidget(scroll)

    def _browse_ab(self, target_le):
        p, _ = QFileDialog.getOpenFileName(self, "Choose Audio", self.dirs["input"],
                                           "Audio Files (*.wav *.flac *.mp3 *.ogg *.m4a);;All Files (*)")
        if p: target_le.setText(p)

    def _update_ac(self):
        try:
            y_a, sr_a = load_audio_file(self.le_a.text().strip())
            y_b, sr_b = load_audio_file(self.le_b.text().strip())
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e)); return

        # ----- Column A -----
        xa = y_a.mean(axis=1) if np.ndim(y_a)==2 else y_a
        tA = np.arange(xa.size)/float(sr_a)
        self.a_time.clear(); ax = self.a_time.fig.add_subplot(111)
        ax.plot(tA, xa, linewidth=0.9); ax.set_title("Time Domain (A)", fontsize=TITLE_SZ)
        ax.set_xlabel("Time [s]", fontsize=LABEL_SZ); ax.set_ylabel("Amplitude", fontsize=LABEL_SZ); ax.grid(True, alpha=0.25)
        self.a_time.finalize(); self.a_time.draw()

        fa, ma = compute_spectrum_fft(xa, sr_a)
        self.a_spec.clear(); ax = self.a_spec.fig.add_subplot(111)
        plot_spectrum(ax, fa, ma); ax.set_title("Frequency Domain (A)", fontsize=TITLE_SZ)
        self.a_spec.finalize(); self.a_spec.draw()

        fpa, pxxa = compute_psd_welch(xa, sr_a)
        self.a_psd.clear(); ax = self.a_psd.fig.add_subplot(111)
        plot_psd(ax, fpa, pxxa); ax.set_title("Power Spectral Density (A)", fontsize=TITLE_SZ)
        self.a_psd.finalize(); self.a_psd.draw()

        # ----- Column B -----
        xb = y_b.mean(axis=1) if np.ndim(y_b)==2 else y_b
        tB = np.arange(xb.size)/float(sr_b)
        self.b_time.clear(); ax = self.b_time.fig.add_subplot(111)
        ax.plot(tB, xb, linewidth=0.9); ax.set_title("Time Domain (B)", fontsize=TITLE_SZ)
        ax.set_xlabel("Time [s]", fontsize=LABEL_SZ); ax.set_ylabel("Amplitude", fontsize=LABEL_SZ); ax.grid(True, alpha=0.25)
        self.b_time.finalize(); self.b_time.draw()

        fb, mb = compute_spectrum_fft(xb, sr_b)
        self.b_spec.clear(); ax = self.b_spec.fig.add_subplot(111)
        plot_spectrum(ax, fb, mb); ax.set_title("Frequency Domain (B)", fontsize=TITLE_SZ)
        self.b_spec.finalize(); self.b_spec.draw()

        fpb, pxxb = compute_psd_welch(xb, sr_b)
        self.b_psd.clear(); ax = self.b_psd.fig.add_subplot(111)
        plot_psd(ax, fpb, pxxb); ax.set_title("Power Spectral Density (B)", fontsize=TITLE_SZ)
        self.b_psd.finalize(); self.b_psd.draw()

        # ----- Metrics -----
        snr_a = compute_snr_blind(y_a)
        snr_b = compute_snr_blind(y_b)
        r, lags, xcorr = compute_correlation(y_a, y_b)

        self.lbl_snr_a.setText(f"Blind SNR (A): {snr_a:.2f} dB")
        self.lbl_snr_b.setText(f"Blind SNR (B): {snr_b:.2f} dB")
        self.lbl_r.setText(f"Pearson r: {r:.3f}")

        self.corr_canvas.clear(); ax = self.corr_canvas.fig.add_subplot(111)
        ax.plot(lags/float(sr_a), xcorr, linewidth=1.0)
        ax.axvline(0.0, color=EDGE, linewidth=0.8, alpha=0.7)
        ax.set_title("Cross-correlation (A vs B)", fontsize=TITLE_SZ)
        ax.set_xlabel("Lag [s]", fontsize=LABEL_SZ); ax.set_ylabel("Normalized cross-corr", fontsize=LABEL_SZ)
        ax.grid(True, alpha=0.25)
        self.corr_canvas.finalize(); self.corr_canvas.draw()

    # ===================== LIVE ANC =====================
    def _init_tab_anc(self):
        lay = QVBoxLayout(self.tab_anc)

        dev_box = QGroupBox("Realtime Chain: Mic → Denoise → Speakers")
        f = QFormLayout(dev_box)
        self.cb_mic2 = QComboBox(); self.cb_spk2 = QComboBox()
        btn_refresh = QPushButton("Refresh Devices"); btn_refresh.clicked.connect(self._refresh_devices2)
        f.addRow("Microphone:", self.cb_mic2); f.addRow("Speaker:", self.cb_spk2); f.addRow(btn_refresh)
        lay.addWidget(dev_box); self._refresh_devices2()

        row = QHBoxLayout()
        self.btn_anc_start = QPushButton("▶ Start Live Denoise")
        self.btn_anc_stop  = QPushButton("■ Stop")
        for b in (self.btn_anc_start, self.btn_anc_stop): b.setMinimumHeight(50)
        self.btn_anc_start.clicked.connect(self._anc_start); self.btn_anc_stop.clicked.connect(self._anc_stop)
        if not HAS_SD:
            for b in (self.btn_anc_start, self.btn_anc_stop): b.setEnabled(False)
        row.addWidget(self.btn_anc_start); row.addWidget(self.btn_anc_stop); row.addStretch(1)
        lay.addLayout(row)

        self.lbl_anc = QLabel("Status: idle"); lay.addWidget(self.lbl_anc); lay.addStretch(1)

    def _refresh_devices2(self):
        self.cb_mic2.clear(); self.cb_spk2.clear()
        if not HAS_SD:
            self.cb_mic2.addItem("sounddevice not installed"); self.cb_spk2.addItem("sounddevice not installed"); return
        ins, outs = list_devices()
        for idx, name, ch in ins:  self.cb_mic2.addItem(f"{name} | in:{ch}", userData=idx)
        for idx, name, ch in outs: self.cb_spk2.addItem(f"{name} | out:{ch}", userData=idx)

    def _anc_start(self):
        if not HAS_SD:
            QMessageBox.information(self, "Live", "Install: pip3 install sounddevice"); return
        mic_idx = self.cb_mic2.currentData(); spk_idx = self.cb_spk2.currentData()
        try:
            self.anc.start(samplerate=48000, blocksize=480, mic_device=mic_idx, spk_device=spk_idx, backend="auto")
            self.lbl_anc.setText(f"Status: {self.anc.status}")
        except Exception as e:
            QMessageBox.critical(self, "ANC Error", str(e)); self.lbl_anc.setText("Status: error")

    def _anc_stop(self):
        try:
            self.anc.stop(); self.lbl_anc.setText("Status: idle")
        except Exception as e:
            QMessageBox.critical(self, "ANC Error", str(e))

    # ---------- about ----------
    def _show_about(self):
        QMessageBox.information(
            self, "About",
            "Two-column analysis (Time/Freq/PSD), per-file Blind SNRs, big correlation value, "
            "and realtime mic→denoise→speakers with low latency. Dark-themed plots matched to QDarkStyle."
        )
