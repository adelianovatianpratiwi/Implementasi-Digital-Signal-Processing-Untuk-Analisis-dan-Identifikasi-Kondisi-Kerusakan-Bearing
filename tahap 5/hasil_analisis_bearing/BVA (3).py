"""
BVA — BEARING VIBRATION ANALYZER
Aplikasi desktop untuk analisis getaran bearing pada dataset CWRU (.mat).

Fitur:
- Memuat empat file .mat (Normal, Inner Race, Ball, Outer Race)
- Membaca sinyal DE_time dan RPM dari file MAT
- Analisis domain waktu, FFT, Welch PSD, dan Envelope Analysis
- Menghitung frekuensi karakteristik FTF, BPFO, BSF, BPFI
- Membandingkan fitur antar-kondisi
- Mengekspor tabel CSV/Excel dan grafik PNG

Instalasi:
    pip install numpy pandas matplotlib scipy openpyxl

Jalankan:
    python BVA.py

Catatan:
- Sampling rate default 12000 Hz adalah konfigurasi awal untuk data CWRU 12 kHz.
  Ubah melalui panel Pengaturan jika dataset yang digunakan memiliki sampling rate lain.
- Geometri SKF 6205 merupakan asumsi awal. Verifikasi spesifikasi bearing sebelum
  menggunakan hasil pencocokan frekuensi sebagai dasar kesimpulan.
- Pencocokan frekuensi adalah indikasi kandidat, bukan diagnosis kerusakan yang pasti.
"""

from __future__ import annotations

import math
import re
import traceback
from pathlib import Path
from tkinter import (
    Tk, Toplevel, StringVar, DoubleVar, IntVar, filedialog, messagebox,
    ttk, BOTH, LEFT, RIGHT, TOP, BOTTOM, X, Y, END, VERTICAL, HORIZONTAL
)

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import (
    welch, find_peaks, butter, sosfiltfilt, hilbert, detrend
)
from scipy.stats import skew, kurtosis

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


APP_NAME = "BEARING VIBRATION ANALYZER"
APP_VERSION = "2.0"

CONDITION_MAP = {
    "97.mat": "Normal",
    "109.mat": "Inner Race Fault",
    "122.mat": "Ball Fault",
    "135.mat": "Outer Race Fault",
}

DEFAULT_RPM = {
    "97.mat": 1796.0,
    "109.mat": 1797.0,
    "122.mat": 1796.0,
    "135.mat": 1796.0,
}

# Nilai awal SKF 6205 — wajib diverifikasi dengan spesifikasi bearing dataset.
DEFAULT_BEARING = {
    "number_of_balls": 9,
    "ball_diameter_mm": 7.94,
    "pitch_diameter_mm": 39.04,
    "contact_angle_deg": 0.0,
}


def safe_float(value, default):
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def find_de_time(mat_data):
    keys = [k for k in mat_data.keys() if not k.startswith("__")]
    candidates = [k for k in keys if "DE_time" in k]
    if not candidates:
        raise KeyError(
            "Variabel DE_time tidak ditemukan. Variabel tersedia: "
            + ", ".join(keys)
        )
    key = candidates[0]
    signal = np.asarray(mat_data[key]).squeeze()
    if signal.ndim != 1 or signal.size < 32:
        raise ValueError(f"Sinyal {key} tidak valid atau terlalu pendek.")
    return signal.astype(float), key


def find_rpm(mat_data, fallback):
    candidates = [k for k in mat_data.keys() if k.endswith("RPM")]
    for key in candidates:
        try:
            values = np.asarray(mat_data[key]).astype(float).ravel()
            values = values[np.isfinite(values)]
            if values.size:
                return float(np.median(values)), key
        except Exception:
            pass
    return float(fallback), "nilai fallback"


def bearing_frequencies(rpm, geometry):
    fr = rpm / 60.0
    n = int(geometry["number_of_balls"])
    d = float(geometry["ball_diameter_mm"])
    D = float(geometry["pitch_diameter_mm"])
    theta = math.radians(float(geometry["contact_angle_deg"]))
    ratio = (d / D) * math.cos(theta)

    return {
        "Shaft": fr,
        "FTF": (fr / 2.0) * (1.0 - ratio),
        "BPFO": (n * fr / 2.0) * (1.0 - ratio),
        "BSF": (D * fr / (2.0 * d)) * (1.0 - ratio**2),
        "BPFI": (n * fr / 2.0) * (1.0 + ratio),
    }


def time_features(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError("Sinyal kosong atau tidak memiliki nilai finite.")
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "rms": rms,
        "peak": peak,
        "peak_to_peak": float(np.ptp(x)),
        "skewness": float(skew(x, bias=False)) if x.size > 2 else 0.0,
        "kurtosis_excess": float(kurtosis(x, fisher=True, bias=False)) if x.size > 3 else 0.0,
        "crest_factor": float(peak / rms) if rms > 0 else np.nan,
    }


def fft_spectrum(x, fs):
    x = np.asarray(x, dtype=float)
    x = detrend(x, type="constant")
    n = len(x)
    window = np.hanning(n)
    spectrum = np.fft.rfft(x * window)
    freq = np.fft.rfftfreq(n, d=1.0 / fs)
    amp = (2.0 / np.sum(window)) * np.abs(spectrum)
    if amp.size:
        amp[0] *= 0.5
        if n % 2 == 0:
            amp[-1] *= 0.5
    return freq, amp


def psd_spectrum(x, fs, nperseg=4096):
    nperseg = min(int(nperseg), len(x))
    if nperseg < 16:
        raise ValueError("Sinyal terlalu pendek untuk analisis PSD.")
    return welch(x, fs=fs, nperseg=nperseg, scaling="density")


def get_envelope_spectrum(x, fs, low_hz, high_hz):
    nyquist = fs / 2.0
    low = max(1.0, float(low_hz))
    high = min(float(high_hz), nyquist * 0.98)
    if low >= high:
        raise ValueError(
            f"Pita envelope tidak valid untuk fs={fs:g} Hz. "
            f"Gunakan batas di bawah Nyquist ({nyquist:g} Hz)."
        )
    sos = butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, np.asarray(x, dtype=float))
    envelope = np.abs(hilbert(filtered))
    env_centered = envelope - np.mean(envelope)
    freq, amp = fft_spectrum(env_centered, fs)
    return freq, amp, envelope, filtered


def top_peaks(freq, amp, max_hz, count=10, prominence_rel=0.02):
    mask = (freq > 0) & (freq <= max_hz)
    f = freq[mask]
    a = amp[mask]
    if len(f) < 3 or not np.any(a > 0):
        return []
    prominence = max(float(np.max(a)) * prominence_rel, np.finfo(float).eps)
    indices, _ = find_peaks(a, prominence=prominence)
    if indices.size == 0:
        indices = np.argsort(a)[-count:]
    indices = sorted(indices, key=lambda i: a[i], reverse=True)[:count]
    return [
        {"frequency_hz": float(f[i]), "magnitude": float(a[i])}
        for i in indices
    ]


def match_characteristic_peaks(peaks, char_freqs, tolerance_hz=2.0, harmonics=3):
    rows = []
    for fault, base_freq in char_freqs.items():
        if fault == "Shaft" or base_freq <= 0:
            continue
        for harmonic in range(1, harmonics + 1):
            target = base_freq * harmonic
            if target <= 0:
                continue
            if not peaks:
                continue
            nearest = min(peaks, key=lambda p: abs(p["frequency_hz"] - target))
            delta = abs(nearest["frequency_hz"] - target)
            rows.append({
                "fault_frequency": fault,
                "harmonic": harmonic,
                "theoretical_hz": target,
                "observed_hz": nearest["frequency_hz"],
                "difference_hz": delta,
                "matched": bool(delta <= tolerance_hz),
                "peak_amplitude": nearest["magnitude"],
            })
    return rows


def analyze_file(path, fs, fallback_rpm, geometry, envelope_band, max_analysis_hz):
    mat = loadmat(path)
    signal, signal_key = find_de_time(mat)
    rpm, rpm_source = find_rpm(mat, fallback_rpm)

    if not np.all(np.isfinite(signal)):
        finite = np.isfinite(signal)
        signal = signal[finite]
    if signal.size < 32:
        raise ValueError("Sinyal memiliki kurang dari 32 sampel valid.")

    duration = len(signal) / fs
    features = time_features(signal)
    fft_f, fft_a = fft_spectrum(signal, fs)
    psd_f, psd_a = psd_spectrum(signal, fs)
    env_f, env_a, envelope, filtered = get_envelope_spectrum(
        signal, fs, envelope_band[0], envelope_band[1]
    )

    char_freqs = bearing_frequencies(rpm, geometry)
    fft_peaks = top_peaks(fft_f, fft_a, max_analysis_hz)
    psd_peaks = top_peaks(psd_f, psd_a, max_analysis_hz)
    env_peaks = top_peaks(env_f, env_a, max_analysis_hz)
    matches = match_characteristic_peaks(env_peaks, char_freqs)

    return {
        "file": path.name,
        "condition": CONDITION_MAP.get(path.name, path.stem),
        "path": str(path),
        "signal_key": signal_key,
        "signal": signal,
        "fs": fs,
        "rpm": rpm,
        "rpm_source": rpm_source,
        "duration_s": duration,
        "features": features,
        "char_freqs": char_freqs,
        "fft": (fft_f, fft_a),
        "psd": (psd_f, psd_a),
        "envelope": envelope,
        "filtered": filtered,
        "envelope_spectrum": (env_f, env_a),
        "fft_peaks": fft_peaks,
        "psd_peaks": psd_peaks,
        "envelope_peaks": env_peaks,
        "matches": matches,
    }


class BVAApp:
    def __init__(self, root):
        self.root = root
        self.root.title(f"{APP_NAME} | v{APP_VERSION}")
        self.root.geometry("1380x880")
        self.root.minsize(1100, 720)

        self.dataset_dir = None
        self.results = {}
        self.selected_condition = None
        self.animation_running = False
        self.animation_angle = 0.0
        self.animation_job = None

        self.fs_var = DoubleVar(value=12000.0)
        self.low_var = DoubleVar(value=1000.0)
        self.high_var = DoubleVar(value=5000.0)
        self.max_hz_var = DoubleVar(value=3000.0)
        self.rpm_vars = {
            name: DoubleVar(value=rpm) for name, rpm in DEFAULT_RPM.items()
        }
        self.nballs_var = IntVar(value=DEFAULT_BEARING["number_of_balls"])
        self.ball_d_var = DoubleVar(value=DEFAULT_BEARING["ball_diameter_mm"])
        self.pitch_d_var = DoubleVar(value=DEFAULT_BEARING["pitch_diameter_mm"])
        self.angle_var = DoubleVar(value=DEFAULT_BEARING["contact_angle_deg"])

        self._configure_style()
        self._build_header()
        self._build_layout()
        self._build_dashboard()
        self._build_analysis_page()
        self._build_comparison_page()
        self._build_machine_page()
        self._build_guide_page()
        self._refresh_status()

    def _configure_style(self):
        self.root.configure(bg="#eef2f7")
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#eef2f7")
        style.configure("Card.TFrame", background="#ffffff")
        style.configure("TLabel", background="#eef2f7", foreground="#1f2937",
                        font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"),
                        foreground="#ffffff", background="#14243a")
        style.configure("Sub.TLabel", font=("Segoe UI", 9),
                        foreground="#d8e1ee", background="#14243a")
        style.configure("CardTitle.TLabel", font=("Segoe UI", 11, "bold"),
                        background="#ffffff", foreground="#26364a")
        style.configure("Metric.TLabel", font=("Segoe UI", 19, "bold"),
                        background="#ffffff", foreground="#14243a")
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=7)
        style.configure("Accent.TButton", background="#2563eb",
                        foreground="#ffffff")
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])
        style.configure("Treeview", rowheight=27, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_header(self):
        header = ttk.Frame(self.root)
        header.pack(fill=X)
        canvas = __import__("tkinter").Canvas(
            header, height=100, bg="#14243a", highlightthickness=0
        )
        canvas.pack(fill=X)
        canvas.create_text(28, 34, anchor="w", text=APP_NAME,
                          fill="white", font=("Segoe UI", 21, "bold"))
        canvas.create_text(30, 69, anchor="w",
                          text="Digital Signal Processing | CWRU Bearing Dataset",
                          fill="#d8e1ee", font=("Segoe UI", 10))
        canvas.create_text(1345, 35, anchor="e", text=f"VERSION {APP_VERSION}",
                          fill="#93c5fd", font=("Segoe UI", 9, "bold"))

    def _build_layout(self):
        body = ttk.Frame(self.root, padding=(14, 12))
        body.pack(fill=BOTH, expand=True)

        sidebar = ttk.Frame(body, width=205, style="Card.TFrame", padding=10)
        sidebar.pack(side=LEFT, fill=Y, padx=(0, 12))
        sidebar.pack_propagate(False)

        ttk.Label(sidebar, text="NAVIGASI", style="CardTitle.TLabel").pack(
            anchor="w", padx=6, pady=(5, 12)
        )
        self.page_buttons = {}
        for key, label in [
            ("dashboard", "Dashboard"),
            ("analysis", "Analisis Sinyal"),
            ("comparison", "Perbandingan"),
            ("machine", "Visual Bearing"),
            ("guide", "Panduan Pengguna"),
        ]:
            btn = ttk.Button(sidebar, text=label,
                             command=lambda k=key: self.show_page(k))
            btn.pack(fill=X, pady=4)
            self.page_buttons[key] = btn

        ttk.Separator(sidebar).pack(fill=X, pady=12)
        ttk.Label(sidebar, text="DATASET", style="CardTitle.TLabel").pack(
            anchor="w", padx=6, pady=(0, 6)
        )
        ttk.Button(sidebar, text="Pilih Folder Dataset",
                   command=self.choose_dataset).pack(fill=X, pady=3)
        ttk.Button(sidebar, text="Jalankan Analisis",
                   style="Accent.TButton",
                   command=self.run_analysis).pack(fill=X, pady=3)
        ttk.Button(sidebar, text="Ekspor Semua Hasil",
                   command=self.export_all).pack(fill=X, pady=3)

        self.dataset_label = ttk.Label(
            sidebar, text="Folder: belum dipilih", wraplength=175,
            background="#ffffff", foreground="#64748b"
        )
        self.dataset_label.pack(anchor="w", padx=6, pady=(9, 4))

        self.status_var = StringVar(value="Siap.")
        status = ttk.Label(self.root, textvariable=self.status_var,
                           relief="sunken", anchor="w", padding=(10, 5))
        status.pack(side=BOTTOM, fill=X)

        self.content = ttk.Frame(body)
        self.content.pack(side=LEFT, fill=BOTH, expand=True)
        self.pages = {}

    def _new_page(self, key):
        page = ttk.Frame(self.content)
        self.pages[key] = page
        return page

    def show_page(self, key):
        for page in self.pages.values():
            page.pack_forget()
        self.pages[key].pack(fill=BOTH, expand=True)
        for name, button in self.page_buttons.items():
            button.state(["pressed"] if name == key else ["!pressed"])
        self._refresh_status()

    def _card(self, parent, title, value, subtitle=""):
        frame = ttk.Frame(parent, style="Card.TFrame", padding=14)
        ttk.Label(frame, text=title, style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(frame, text=value, style="Metric.TLabel").pack(anchor="w", pady=5)
        if subtitle:
            ttk.Label(frame, text=subtitle, background="#ffffff",
                      foreground="#64748b", wraplength=220).pack(anchor="w")
        return frame

    def _build_dashboard(self):
        page = self._new_page("dashboard")
        ttk.Label(page, text="Dashboard", font=("Segoe UI", 18, "bold")).pack(
            anchor="w", pady=(0, 12)
        )
        metrics = ttk.Frame(page)
        metrics.pack(fill=X)
        self.metric_files = self._card(metrics, "Dataset dianalisis", "0", "Jumlah kondisi yang berhasil diproses.")
        self.metric_fs = self._card(metrics, "Sampling rate", "12 kHz", "Frekuensi sampling konfigurasi.")
        self.metric_rpm = self._card(metrics, "Rata-rata RPM", "—", "Kecepatan putar dari metadata/fallback.")
        self.metric_files.pack(side=LEFT, fill=X, expand=True, padx=(0, 8))
        self.metric_fs.pack(side=LEFT, fill=X, expand=True, padx=8)
        self.metric_rpm.pack(side=LEFT, fill=X, expand=True, padx=(8, 0))

        settings = ttk.LabelFrame(page, text="Pengaturan Analisis", padding=12)
        settings.pack(fill=X, pady=14)
        self._setting_entry(settings, "Sampling rate (Hz)", self.fs_var, 0, 0)
        self._setting_entry(settings, "Envelope low (Hz)", self.low_var, 0, 2)
        self._setting_entry(settings, "Envelope high (Hz)", self.high_var, 0, 4)
        self._setting_entry(settings, "Batas analisis (Hz)", self.max_hz_var, 1, 0)

        geom = ttk.LabelFrame(page, text="Geometri Bearing (asumsi awal SKF 6205)", padding=12)
        geom.pack(fill=X, pady=(0, 12))
        self._setting_entry(geom, "Jumlah bola", self.nballs_var, 0, 0)
        self._setting_entry(geom, "Diameter bola (mm)", self.ball_d_var, 0, 2)
        self._setting_entry(geom, "Pitch diameter (mm)", self.pitch_d_var, 0, 4)
        self._setting_entry(geom, "Contact angle (°)", self.angle_var, 1, 0)

        rpm_frame = ttk.LabelFrame(page, text="RPM Fallback per File (dipakai jika RPM tidak ditemukan)", padding=12)
        rpm_frame.pack(fill=X)
        for i, (filename, variable) in enumerate(self.rpm_vars.items()):
            ttk.Label(rpm_frame, text=filename).grid(row=0, column=i*2, sticky="w", padx=5)
            ttk.Entry(rpm_frame, textvariable=variable, width=10).grid(
                row=0, column=i*2+1, sticky="w", padx=5
            )

        note = ttk.Label(
            page,
            text=("Catatan: pastikan sampling rate, RPM, dan geometri bearing sesuai metadata "
                  "dataset. Parameter di atas dapat diubah sebelum analisis."),
            wraplength=900, foreground="#92400e"
        )
        note.pack(anchor="w", pady=12)

    def _setting_entry(self, parent, label, variable, row, col):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=5, pady=5)
        ttk.Entry(parent, textvariable=variable, width=13).grid(
            row=row, column=col+1, sticky="w", padx=5, pady=5
        )

    def _build_analysis_page(self):
        page = self._new_page("analysis")
        ttk.Label(page, text="Analisis Sinyal", font=("Segoe UI", 18, "bold")).pack(
            anchor="w", pady=(0, 8)
        )
        toolbar = ttk.Frame(page)
        toolbar.pack(fill=X, pady=(0, 8))
        ttk.Label(toolbar, text="Kondisi:").pack(side=LEFT, padx=(0, 5))
        self.condition_var = StringVar(value="")
        self.condition_combo = ttk.Combobox(
            toolbar, textvariable=self.condition_var, state="readonly", width=25
        )
        self.condition_combo.pack(side=LEFT)
        self.condition_combo.bind("<<ComboboxSelected>>", self.update_signal_plot)
        ttk.Button(toolbar, text="Simpan Grafik Kondisi",
                   command=self.save_selected_plot).pack(side=RIGHT)

        self.analysis_info = ttk.Label(
            page, text="Pilih folder dataset lalu jalankan analisis.",
            foreground="#64748b"
        )
        self.analysis_info.pack(anchor="w", pady=(0, 5))

        self.analysis_fig, self.analysis_axes = plt.subplots(
            2, 2, figsize=(10, 6), constrained_layout=True
        )
        self.analysis_fig.patch.set_facecolor("white")
        self.analysis_canvas = FigureCanvasTkAgg(self.analysis_fig, master=page)
        self.analysis_canvas.get_tk_widget().pack(fill=BOTH, expand=True)
        nav = NavigationToolbar2Tk(self.analysis_canvas, page, pack_toolbar=False)
        nav.update()
        nav.pack(side=BOTTOM, fill=X)

    def _build_comparison_page(self):
        page = self._new_page("comparison")
        ttk.Label(page, text="Perbandingan Kondisi Bearing",
                  font=("Segoe UI", 18, "bold")).pack(anchor="w", pady=(0, 8))
        self.summary_columns = (
            "condition", "rpm", "duration_s", "rms", "std",
            "kurtosis_excess", "crest_factor"
        )
        self.summary_tree = ttk.Treeview(
            page, columns=self.summary_columns, show="headings", height=7
        )
        headings = {
            "condition": "Kondisi", "rpm": "RPM", "duration_s": "Durasi (s)",
            "rms": "RMS", "std": "STD", "kurtosis_excess": "Kurtosis",
            "crest_factor": "Crest Factor"
        }
        widths = {
            "condition": 180, "rpm": 80, "duration_s": 95, "rms": 95,
            "std": 95, "kurtosis_excess": 100, "crest_factor": 110
        }
        for col in self.summary_columns:
            self.summary_tree.heading(col, text=headings[col])
            self.summary_tree.column(col, width=widths[col], anchor="center")
        self.summary_tree.pack(fill=X, pady=(0, 10))

        self.comparison_fig, self.comparison_ax = plt.subplots(
            1, 2, figsize=(10, 4), constrained_layout=True
        )
        self.comparison_canvas = FigureCanvasTkAgg(self.comparison_fig, master=page)
        self.comparison_canvas.get_tk_widget().pack(fill=BOTH, expand=True)
        nav = NavigationToolbar2Tk(self.comparison_canvas, page, pack_toolbar=False)
        nav.update()
        nav.pack(side=BOTTOM, fill=X)

        self.match_text = __import__("tkinter").Text(
            page, height=7, wrap="word", font=("Consolas", 9)
        )
        self.match_text.pack(fill=X, pady=(8, 0))
        self.match_text.insert(
            END, "Hasil pencocokan frekuensi karakteristik akan tampil setelah analisis."
        )
        self.match_text.configure(state="disabled")

    def _build_machine_page(self):
        page = self._new_page("machine")
        ttk.Label(page, text="Visualisasi Bearing",
                  font=("Segoe UI", 18, "bold")).pack(anchor="w", pady=(0, 8))
        ttk.Label(
            page,
            text=("Ilustrasi penampang bearing: outer race, inner race, bola bearing, "
                  "dan poros. Animasi bersifat ilustratif, bukan simulasi dinamika kontak."),
            foreground="#64748b", wraplength=900
        ).pack(anchor="w", pady=(0, 10))

        controls = ttk.Frame(page)
        controls.pack(fill=X, pady=(0, 8))
        ttk.Button(controls, text="▶ Mulai Rotasi",
                   command=self.start_bearing_animation,
                   style="Accent.TButton").pack(side=LEFT, padx=(0, 6))
        ttk.Button(controls, text="Ⅱ Jeda",
                   command=self.pause_bearing_animation).pack(side=LEFT)
        ttk.Button(controls, text="Atur Ulang",
                   command=self.reset_bearing_animation).pack(side=LEFT, padx=6)

        self.animation_speed = DoubleVar(value=1.0)
        ttk.Label(controls, text="Kecepatan visual:").pack(side=LEFT, padx=(20, 5))
        ttk.Scale(controls, from_=0.2, to=3.0, variable=self.animation_speed,
                  orient=HORIZONTAL, length=180).pack(side=LEFT)

        visual_frame = ttk.Frame(page, style="Card.TFrame", padding=10)
        visual_frame.pack(fill=BOTH, expand=True)
        self.bearing_canvas = __import__("tkinter").Canvas(
            visual_frame, bg="#f8fafc", highlightthickness=0
        )
        self.bearing_canvas.pack(fill=BOTH, expand=True)
        self.bearing_canvas.bind("<Configure>", lambda event: self.draw_bearing())
        self.draw_bearing()

        self.animation_note = ttk.Label(
            page, text="Status: dijeda | Putar inner race dan poros secara ilustratif.",
            foreground="#475569"
        )
        self.animation_note.pack(anchor="w", pady=(8, 0))

    def draw_bearing(self):
        if not hasattr(self, "bearing_canvas"):
            return
        canvas = self.bearing_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 600)
        height = max(canvas.winfo_height(), 380)
        cx, cy = width / 2, height / 2 - 5

        # Proporsi ilustrasi penampang radial bearing.
        outer_r = min(width * 0.28, height * 0.39, 190)
        inner_outer_r = outer_r * 0.69
        inner_inner_r = outer_r * 0.48
        ball_r = outer_r * 0.105
        pitch_r = (inner_outer_r + outer_r * 0.91) / 2

        # Outer race: cincin statis.
        canvas.create_oval(cx-outer_r, cy-outer_r, cx+outer_r, cy+outer_r,
                           fill="#64748b", outline="#334155", width=3)
        canvas.create_oval(cx-outer_r*0.82, cy-outer_r*0.82,
                           cx+outer_r*0.82, cy+outer_r*0.82,
                           fill="#f8fafc", outline="#334155", width=2)

        # Inner race berputar: gunakan rotasi visual berupa penanda radial.
        canvas.create_oval(cx-inner_outer_r, cy-inner_outer_r,
                           cx+inner_outer_r, cy+inner_outer_r,
                           fill="#94a3b8", outline="#334155", width=3)
        canvas.create_oval(cx-inner_inner_r, cy-inner_inner_r,
                           cx+inner_inner_r, cy+inner_inner_r,
                           fill="#f8fafc", outline="#334155", width=2)

        # Poros.
        shaft_r = inner_inner_r * 0.73
        canvas.create_oval(cx-shaft_r, cy-shaft_r, cx+shaft_r, cy+shaft_r,
                           fill="#cbd5e1", outline="#475569", width=2)
        canvas.create_text(cx, cy, text="POROS", fill="#334155",
                           font=("Segoe UI", 10, "bold"))

        # Bola-bola bearing dan titik penanda yang ikut berputar.
        ball_count = 9
        for i in range(ball_count):
            angle = (2 * math.pi * i / ball_count) + self.animation_angle
            bx = cx + pitch_r * math.cos(angle)
            by = cy + pitch_r * math.sin(angle)
            canvas.create_oval(bx-ball_r, by-ball_r, bx+ball_r, by+ball_r,
                               fill="#dbeafe", outline="#2563eb", width=2)
            # Titik pada bola agar rotasi masing-masing bola tampak.
            dot_r = ball_r * 0.18
            dx = bx + ball_r * 0.48 * math.cos(-2.0 * self.animation_angle + i)
            dy = by + ball_r * 0.48 * math.sin(-2.0 * self.animation_angle + i)
            canvas.create_oval(dx-dot_r, dy-dot_r, dx+dot_r, dy+dot_r,
                               fill="#1d4ed8", outline="")

        # Penanda rotasi pada inner race.
        mark_angle = self.animation_angle
        mx = cx + inner_outer_r * 0.88 * math.cos(mark_angle)
        my = cy + inner_outer_r * 0.88 * math.sin(mark_angle)
        canvas.create_line(cx, cy, mx, my, fill="#dc2626", width=3,
                           arrow="last")

        # Label komponen.
        label_x = min(width - 170, cx + outer_r + 35)
        canvas.create_text(label_x, cy-outer_r*0.72, anchor="w",
                           text="Outer race\n(cincin luar, statis)",
                           fill="#334155", font=("Segoe UI", 9))
        canvas.create_line(cx+outer_r*0.78, cy-outer_r*0.62,
                           label_x-8, cy-outer_r*0.62, fill="#64748b")
        canvas.create_text(label_x, cy-outer_r*0.18, anchor="w",
                           text="Bola bearing",
                           fill="#1d4ed8", font=("Segoe UI", 9))
        canvas.create_line(cx+pitch_r*0.78, cy- pitch_r*0.62,
                           label_x-8, cy-outer_r*0.18, fill="#2563eb")
        canvas.create_text(label_x, cy+outer_r*0.38, anchor="w",
                           text="Inner race\n(cincin dalam, berputar)",
                           fill="#334155", font=("Segoe UI", 9))
        canvas.create_line(cx+inner_outer_r*0.75, cy+inner_outer_r*0.45,
                           label_x-8, cy+outer_r*0.38, fill="#64748b")

        canvas.create_text(18, 18, anchor="nw",
                           text="MODEL ILUSTRASI PENAMPANG BEARING",
                           fill="#14243a", font=("Segoe UI", 10, "bold"))
        canvas.create_text(18, height-18, anchor="sw",
                           text="Biru: bola bearing  |  Merah: penanda arah putaran inner race",
                           fill="#64748b", font=("Segoe UI", 9))

    def start_bearing_animation(self):
        if self.animation_running:
            return
        self.animation_running = True
        self.animation_note.configure(text="Status: animasi berjalan.")
        self._animate_bearing()

    def pause_bearing_animation(self):
        self.animation_running = False
        if self.animation_job is not None:
            try:
                self.root.after_cancel(self.animation_job)
            except Exception:
                pass
            self.animation_job = None
        if hasattr(self, "animation_note"):
            self.animation_note.configure(text="Status: dijeda.")

    def reset_bearing_animation(self):
        self.pause_bearing_animation()
        self.animation_angle = 0.0
        self.draw_bearing()
        self.animation_note.configure(text="Status: diatur ulang.")

    def _animate_bearing(self):
        if not self.animation_running:
            return
        speed = max(0.2, float(self.animation_speed.get()))
        self.animation_angle = (self.animation_angle + 0.035 * speed) % (2 * math.pi)
        self.draw_bearing()
        self.animation_job = self.root.after(30, self._animate_bearing)

    def _build_guide_page(self):
        page = self._new_page("guide")
        ttk.Label(page, text="Panduan Pengguna", font=("Segoe UI", 18, "bold")).pack(
            anchor="w", pady=(0, 10)
        )
        guide = __import__("tkinter").Text(
            page, wrap="word", font=("Segoe UI", 10), padx=14, pady=12
        )
        guide.pack(fill=BOTH, expand=True)
        content = """LANGKAH PENGGUNAAN

1. Siapkan folder dataset yang berisi file:
   - 97.mat   : Normal
   - 109.mat  : Inner Race Fault
   - 122.mat  : Ball Fault
   - 135.mat  : Outer Race Fault

2. Klik "Pilih Folder Dataset", lalu pilih folder yang berisi file .mat tersebut.

3. Buka Dashboard dan periksa parameter:
   - Sampling rate (Hz)
   - RPM fallback per file
   - Geometri bearing
   - Rentang filter Envelope Analysis

4. Klik "Jalankan Analisis". Aplikasi akan membaca variabel DE_time dan RPM
   (jika tersedia), lalu menghitung fitur domain waktu, FFT, Welch PSD,
   Envelope Analysis, dan pencocokan frekuensi karakteristik.

5. Buka "Analisis Sinyal" untuk melihat waveform, FFT, PSD, dan spektrum envelope
   dari setiap kondisi.

6. Buka "Visual Bearing" untuk melihat ilustrasi komponen bearing dan animasi
   rotasi inner race, poros, serta bola bearing.

7. Buka "Perbandingan" untuk melihat ringkasan fitur antar-kondisi dan hasil
   pencocokan frekuensi karakteristik.

8. Klik "Ekspor Semua Hasil" untuk menyimpan tabel CSV, workbook Excel,
   grafik PNG, dan ringkasan TXT.

INTERPRETASI
- RMS menggambarkan tingkat energi/amplitudo efektif sinyal.
- Kurtosis dapat membantu mengidentifikasi impuls/transien, tetapi sensitif
  terhadap outlier dan panjang data.
- FFT menunjukkan komponen frekuensi sinyal.
- Welch PSD memperkirakan distribusi daya terhadap frekuensi.
- Envelope Analysis membantu menonjolkan impuls berulang yang termodulasi
  pada frekuensi karakteristik bearing.
- FTF, BPFO, BSF, dan BPFI dihitung secara teoritis dari RPM dan geometri.

PERINGATAN TEKNIS
Puncak spektrum yang berdekatan dengan frekuensi karakteristik hanya merupakan
indikasi kandidat. Jangan menyimpulkan jenis kerusakan dari satu puncak saja.
Pertimbangkan harmonik, sideband, resonansi, RPM, geometri, sampling rate,
resolusi frekuensi, pita filter, serta kualitas sinyal.

Geometri SKF 6205 dan RPM fallback merupakan nilai awal. Verifikasi terhadap
metadata dataset dan spesifikasi bearing yang benar sebelum pelaporan.
"""
        guide.insert("1.0", content)
        guide.configure(state="disabled")

    def _refresh_status(self):
        folder = str(self.dataset_dir) if self.dataset_dir else "belum dipilih"
        self.status_var.set(
            f"Dataset: {folder} | Kondisi berhasil dianalisis: {len(self.results)}"
        )

    def choose_dataset(self):
        selected = filedialog.askdirectory(title="Pilih folder dataset CWRU")
        if not selected:
            return
        self.dataset_dir = Path(selected)
        self.dataset_label.configure(text=f"Folder:\n{self.dataset_dir}")
        missing = [f for f in CONDITION_MAP if not (self.dataset_dir / f).exists()]
        if missing:
            messagebox.showwarning(
                "File belum lengkap",
                "Folder dipilih, tetapi file berikut tidak ditemukan:\n"
                + "\n".join(missing)
            )
        else:
            messagebox.showinfo("Dataset dipilih", "Folder dataset berhasil dipilih.")
        self._refresh_status()

    def _get_geometry(self):
        geometry = {
            "number_of_balls": int(self.nballs_var.get()),
            "ball_diameter_mm": float(self.ball_d_var.get()),
            "pitch_diameter_mm": float(self.pitch_d_var.get()),
            "contact_angle_deg": float(self.angle_var.get()),
        }
        if geometry["number_of_balls"] <= 0:
            raise ValueError("Jumlah bola harus lebih dari 0.")
        if geometry["ball_diameter_mm"] <= 0 or geometry["pitch_diameter_mm"] <= 0:
            raise ValueError("Diameter bearing harus lebih dari 0.")
        if geometry["ball_diameter_mm"] >= geometry["pitch_diameter_mm"]:
            raise ValueError("Diameter bola harus lebih kecil dari pitch diameter.")
        return geometry

    def run_analysis(self):
        if self.dataset_dir is None:
            messagebox.showwarning("Dataset belum dipilih", "Pilih folder dataset terlebih dahulu.")
            return
        try:
            fs = float(self.fs_var.get())
            low = float(self.low_var.get())
            high = float(self.high_var.get())
            max_hz = float(self.max_hz_var.get())
            if fs <= 0 or low <= 0 or high <= low or max_hz <= 0:
                raise ValueError("Periksa sampling rate dan batas frekuensi.")
            if high >= fs / 2:
                raise ValueError("Envelope high harus lebih kecil dari Nyquist (fs/2).")
            geometry = self._get_geometry()
        except Exception as exc:
            messagebox.showerror("Parameter tidak valid", str(exc))
            return

        files = [self.dataset_dir / name for name in CONDITION_MAP]
        missing = [p.name for p in files if not p.exists()]
        if missing:
            messagebox.showerror(
                "Dataset tidak lengkap",
                "File berikut tidak ditemukan:\n" + "\n".join(missing)
            )
            return

        self.status_var.set("Sedang menganalisis dataset...")
        self.root.update_idletasks()
        new_results = {}
        errors = []
        for path in files:
            fallback = self.rpm_vars[path.name].get()
            try:
                result = analyze_file(
                    path=path,
                    fs=fs,
                    fallback_rpm=fallback,
                    geometry=geometry,
                    envelope_band=(low, high),
                    max_analysis_hz=max_hz,
                )
                new_results[result["condition"]] = result
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")

        self.results = new_results
        self._refresh_status()
        self._update_dashboard_metrics()
        self._update_condition_options()
        self._update_comparison()

        if self.results:
            self.show_page("analysis")
            self.condition_var.set(next(iter(self.results)))
            self.update_signal_plot()
        if errors:
            messagebox.showwarning(
                "Analisis selesai dengan peringatan",
                "Sebagian file gagal dianalisis:\n\n" + "\n".join(errors)
            )
        elif self.results:
            messagebox.showinfo(
                "Analisis selesai",
                f"Berhasil menganalisis {len(self.results)} kondisi bearing."
            )
        else:
            messagebox.showerror("Analisis gagal", "Tidak ada file yang berhasil dianalisis.")
        self._refresh_status()

    def _update_dashboard_metrics(self):
        for child in self.metric_files.winfo_children():
            if isinstance(child, ttk.Label) and child.cget("style") == "Metric.TLabel":
                child.configure(text=str(len(self.results)))
        for child in self.metric_fs.winfo_children():
            if isinstance(child, ttk.Label) and child.cget("style") == "Metric.TLabel":
                child.configure(text=f"{self.fs_var.get()/1000:g} kHz")
        mean_rpm = np.mean([r["rpm"] for r in self.results.values()]) if self.results else np.nan
        for child in self.metric_rpm.winfo_children():
            if isinstance(child, ttk.Label) and child.cget("style") == "Metric.TLabel":
                child.configure(text=f"{mean_rpm:.0f}" if np.isfinite(mean_rpm) else "—")

    def _update_condition_options(self):
        names = list(self.results.keys())
        self.condition_combo["values"] = names
        if names and self.condition_var.get() not in names:
            self.condition_var.set(names[0])

    def update_signal_plot(self, event=None):
        condition = self.condition_var.get()
        if condition not in self.results:
            return
        item = self.results[condition]
        fs = item["fs"]
        signal = item["signal"]
        n_plot = min(len(signal), int(fs * 0.25))
        time = np.arange(n_plot) / fs
        fft_f, fft_a = item["fft"]
        psd_f, psd_a = item["psd"]
        env_f, env_a = item["envelope_spectrum"]

        for ax in self.analysis_axes.flat:
            ax.clear()
            ax.grid(True, alpha=0.25)
        self.analysis_axes[0, 0].plot(time, signal[:n_plot], linewidth=0.7)
        self.analysis_axes[0, 0].set_title("Waveform (cuplikan 0,25 detik)")
        self.analysis_axes[0, 0].set_xlabel("Waktu (s)")
        self.analysis_axes[0, 0].set_ylabel("Amplitudo")

        self.analysis_axes[0, 1].plot(fft_f, fft_a, linewidth=0.7)
        self.analysis_axes[0, 1].set_xlim(0, float(self.max_hz_var.get()))
        self.analysis_axes[0, 1].set_title("FFT")
        self.analysis_axes[0, 1].set_xlabel("Frekuensi (Hz)")
        self.analysis_axes[0, 1].set_ylabel("Amplitudo")

        self.analysis_axes[1, 0].plot(psd_f, psd_a, linewidth=0.7)
        self.analysis_axes[1, 0].set_xlim(0, float(self.max_hz_var.get()))
        self.analysis_axes[1, 0].set_title("Welch PSD")
        self.analysis_axes[1, 0].set_xlabel("Frekuensi (Hz)")
        self.analysis_axes[1, 0].set_ylabel("PSD")

        self.analysis_axes[1, 1].plot(env_f, env_a, linewidth=0.7)
        self.analysis_axes[1, 1].set_xlim(0, float(self.max_hz_var.get()))
        self.analysis_axes[1, 1].set_title("Envelope Spectrum")
        self.analysis_axes[1, 1].set_xlabel("Frekuensi (Hz)")
        self.analysis_axes[1, 1].set_ylabel("Amplitudo")

        self.analysis_fig.suptitle(condition, fontsize=12, fontweight="bold")
        self.analysis_canvas.draw_idle()

        feat = item["features"]
        self.analysis_info.configure(
            text=(f"File: {item['file']} | RPM: {item['rpm']:.1f} ({item['rpm_source']}) | "
                  f"Durasi: {item['duration_s']:.3f} s | RMS: {feat['rms']:.5g} | "
                  f"Kurtosis: {feat['kurtosis_excess']:.4g}")
        )

    def _update_comparison(self):
        for row in self.summary_tree.get_children():
            self.summary_tree.delete(row)
        for condition, item in self.results.items():
            f = item["features"]
            values = (
                condition, f"{item['rpm']:.1f}", f"{item['duration_s']:.3f}",
                f"{f['rms']:.5g}", f"{f['std']:.5g}",
                f"{f['kurtosis_excess']:.4g}", f"{f['crest_factor']:.4g}"
            )
            self.summary_tree.insert("", END, values=values)

        for ax in self.comparison_ax:
            ax.clear()
            ax.grid(axis="y", alpha=0.25)
        if self.results:
            names = list(self.results)
            rms_values = [self.results[n]["features"]["rms"] for n in names]
            kurt_values = [self.results[n]["features"]["kurtosis_excess"] for n in names]
            self.comparison_ax[0].bar(names, rms_values)
            self.comparison_ax[0].set_title("Perbandingan RMS")
            self.comparison_ax[0].set_ylabel("RMS")
            self.comparison_ax[0].tick_params(axis="x", rotation=18)
            self.comparison_ax[1].bar(names, kurt_values)
            self.comparison_ax[1].set_title("Perbandingan Kurtosis")
            self.comparison_ax[1].set_ylabel("Kurtosis excess")
            self.comparison_ax[1].tick_params(axis="x", rotation=18)
        self.comparison_canvas.draw_idle()

        lines = []
        for condition, item in self.results.items():
            lines.append(f"{condition}\n")
            lines.append("Frekuensi teoritis (Hz):\n")
            for name, value in item["char_freqs"].items():
                lines.append(f"  {name:6s}: {value:9.3f}\n")
            matched = [m for m in item["matches"] if m["matched"]]
            lines.append("Kandidat pencocokan envelope:\n")
            if matched:
                for m in matched:
                    lines.append(
                        f"  {m['fault_frequency']} x{m['harmonic']}: "
                        f"teori {m['theoretical_hz']:.2f} Hz, "
                        f"teramati {m['observed_hz']:.2f} Hz\n"
                    )
            else:
                lines.append("  Tidak ada puncak yang cocok dalam toleransi 2 Hz.\n")
            lines.append("\n")
        self.match_text.configure(state="normal")
        self.match_text.delete("1.0", END)
        self.match_text.insert("1.0", "".join(lines) if lines else "Belum ada hasil.")
        self.match_text.configure(state="disabled")

    def save_selected_plot(self):
        condition = self.condition_var.get()
        if condition not in self.results:
            messagebox.showwarning("Belum ada hasil", "Jalankan analisis terlebih dahulu.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=f"BVA_{condition.replace(' ', '_')}.png",
            filetypes=[("PNG image", "*.png")]
        )
        if path:
            self.analysis_fig.savefig(path, dpi=180, bbox_inches="tight")
            messagebox.showinfo("Grafik tersimpan", f"Grafik disimpan di:\n{path}")

    def export_all(self):
        if not self.results:
            messagebox.showwarning("Belum ada hasil", "Jalankan analisis terlebih dahulu.")
            return
        folder = filedialog.askdirectory(title="Pilih folder penyimpanan hasil")
        if not folder:
            return
        out = Path(folder) / "hasil_analisis_bearing"
        out.mkdir(parents=True, exist_ok=True)

        summary_rows = []
        char_rows = []
        peak_rows = []
        match_rows = []
        for condition, item in self.results.items():
            row = {
                "condition": condition, "file": item["file"], "rpm": item["rpm"],
                "sampling_rate_hz": item["fs"], "duration_s": item["duration_s"],
                **item["features"]
            }
            summary_rows.append(row)
            for name, value in item["char_freqs"].items():
                char_rows.append({"condition": condition, "frequency_type": name,
                                  "frequency_hz": value})
            for spectrum_name, peaks in [
                ("FFT", item["fft_peaks"]), ("PSD", item["psd_peaks"]),
                ("Envelope", item["envelope_peaks"])
            ]:
                for rank, peak in enumerate(peaks, start=1):
                    peak_rows.append({
                        "condition": condition, "spectrum": spectrum_name,
                        "rank": rank, **peak
                    })
            for match in item["matches"]:
                match_rows.append({"condition": condition, **match})

            # Grafik individual: waveform, FFT, PSD, envelope
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
            signal = item["signal"]
            n_plot = min(len(signal), int(item["fs"] * 0.25))
            axes[0, 0].plot(np.arange(n_plot) / item["fs"], signal[:n_plot], lw=0.7)
            axes[0, 0].set(title="Waveform", xlabel="Waktu (s)", ylabel="Amplitudo")
            axes[0, 1].plot(*item["fft"], lw=0.7)
            axes[0, 1].set(title="FFT", xlabel="Frekuensi (Hz)", ylabel="Amplitudo",
                           xlim=(0, float(self.max_hz_var.get())))
            axes[1, 0].plot(*item["psd"], lw=0.7)
            axes[1, 0].set(title="Welch PSD", xlabel="Frekuensi (Hz)", ylabel="PSD",
                           xlim=(0, float(self.max_hz_var.get())))
            axes[1, 1].plot(*item["envelope_spectrum"], lw=0.7)
            axes[1, 1].set(title="Envelope Spectrum", xlabel="Frekuensi (Hz)",
                           ylabel="Amplitudo", xlim=(0, float(self.max_hz_var.get())))
            for ax in axes.flat:
                ax.grid(True, alpha=0.25)
            fig.suptitle(condition)
            filename = re.sub(r"[^A-Za-z0-9_-]+", "_", condition.lower())
            fig.savefig(out / f"analisis_{filename}.png", dpi=180)
            plt.close(fig)

        summary_df = pd.DataFrame(summary_rows)
        char_df = pd.DataFrame(char_rows)
        peaks_df = pd.DataFrame(peak_rows)
        matches_df = pd.DataFrame(match_rows)

        summary_df.to_csv(out / "ringkasan_fitur.csv", index=False)
        char_df.to_csv(out / "frekuensi_karakteristik.csv", index=False)
        peaks_df.to_csv(out / "puncak_spektrum.csv", index=False)
        matches_df.to_csv(out / "pencocokan_frekuensi.csv", index=False)

        try:
            with pd.ExcelWriter(out / "hasil_analisis_bearing.xlsx", engine="openpyxl") as writer:
                summary_df.to_excel(writer, sheet_name="Ringkasan Fitur", index=False)
                char_df.to_excel(writer, sheet_name="Frekuensi Karakteristik", index=False)
                peaks_df.to_excel(writer, sheet_name="Puncak Spektrum", index=False)
                matches_df.to_excel(writer, sheet_name="Pencocokan", index=False)
        except Exception as exc:
            messagebox.showwarning("Excel tidak dibuat", f"CSV dan grafik tersimpan.\nDetail: {exc}")

        report = [
            "RINGKASAN ANALISIS BEARING VIBRATION ANALYZER",
            "=" * 55,
            f"Sampling rate: {self.fs_var.get():g} Hz",
            f"Geometri bearing: {self._get_geometry()}",
            "",
            "RINGKASAN KONDISI:"
        ]
        for _, row in summary_df.iterrows():
            report.append(
                f"- {row['condition']}: RPM={row['rpm']:.1f}, "
                f"RMS={row['rms']:.6g}, Kurtosis={row['kurtosis_excess']:.5g}, "
                f"Crest Factor={row['crest_factor']:.5g}"
            )
        report += [
            "",
            "CATATAN INTERPRETASI:",
            "Pencocokan puncak dengan frekuensi karakteristik merupakan indikasi kandidat,",
            "bukan diagnosis pasti. Verifikasi RPM, geometri bearing, sampling rate,",
            "resolusi frekuensi, pita filter, harmonik, sideband, resonansi, dan kualitas sinyal."
        ]
        (out / "ringkasan_analisis.txt").write_text("\n".join(report), encoding="utf-8")

        messagebox.showinfo(
            "Ekspor selesai",
            f"Semua hasil berhasil disimpan di:\n{out}"
        )

    def run(self):
        self.root.mainloop()


def main():
    root = Tk()
    app = BVAApp(root)
    app.run()


if __name__ == "__main__":
    main()
