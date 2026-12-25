import math
import queue
import sys
import threading
import time
import tkinter as tk
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import HIGHPASS_HZ, SAMPLE_RATE
from realtime_whistle_control import (
    COMMAND_MAP,
    DEFAULT_CONFIG,
    WhistleController,
    WhistlePredictor,
)

BLOCK_SEC = 0.05
CALIBRATE_SEC = 1.0
PRE_ROLL_SEC = 0.30
MIN_UTTERANCE_SEC = 0.25
MAX_UTTERANCE_SEC = 4.0
DEFAULT_SILENCE_END_SEC = 0.65
DEFAULT_VAD_START = 0.0150
METER_MAX_RMS = 0.0800
POLL_INTERVAL_MS = 40

TONAL_MIN_HZ = 500.0
TONAL_MAX_HZ = 4000.0
TONAL_PEAK_HALF_WIDTH_HZ = 120.0  # Tepe frekansının +/-120 Hz çevresindeki enerjiye bakar
DEFAULT_MIN_TONALITY = 0.45       # 0..1 arası (yüksek = daha saf ıslık)

COMMAND_LABELS_TR = {
    "C01": "Volume Up (Ses +)",
    "C02": "Volume Down (Ses -)",
    "C03": "Play / Pause (Oynat/Dur)",
    "C04": "Next (Sonraki)",
    "C05": "Previous (Önceki)",
    "C06": "Scroll Up (Yukarı)",
    "C07": "Scroll Down (Aşağı)",
    "C08": "Left (Sol)",
    "C09": "Right (Sağ)",
    "C10": "Enter / Select (Aktivasyon)",
}

COMMAND_PATTERNS = {
    "C01": "1 yükselme",
    "C02": "1 alçalma",
    "C03": "U-K-U",
    "C04": "K-U",
    "C05": "U-K",
    "C06": "K-K",
    "C07": "U-U",
    "C08": "U-K-K",
    "C09": "K-K-U",
    "C10": "K-U-K",
}


def resample_to_target(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Resample mono float audio to 16 kHz if a mic device rejects 16 kHz capture."""
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    gcd = math.gcd(int(orig_sr), int(target_sr))
    return resample_poly(audio.astype(np.float64), int(target_sr) // gcd, int(orig_sr) // gcd).astype(np.float32)


def compute_whistle_tonality(chunk_f64: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Return (tonality_ratio, peak_hz) inside [500, 4000] Hz using Hann-windowed FFT."""
    if chunk_f64.size < 64:
        return 0.0, 0.0
    windowed = chunk_f64 * np.hanning(chunk_f64.size)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    freqs = np.fft.rfftfreq(chunk_f64.size, 1.0 / sample_rate)

    band_mask = (freqs >= TONAL_MIN_HZ) & (freqs <= TONAL_MAX_HZ)
    if not np.any(band_mask):
        return 0.0, 0.0

    band_power = power[band_mask]
    band_freqs = freqs[band_mask]
    total_power = float(np.sum(band_power))
    if total_power < 1e-12:
        return 0.0, 0.0

    peak_idx = int(np.argmax(band_power))
    peak_hz = float(band_freqs[peak_idx])
    peak_mask = np.abs(band_freqs - peak_hz) <= TONAL_PEAK_HALF_WIDTH_HZ
    tonality = float(np.sum(band_power[peak_mask])) / total_power
    return tonality, peak_hz


def classify_mic_signal(
    raw_rms: float,
    hp_rms: float,
    recent_raw_max: float,
    start_thresh: float,
    recording: bool,
    tonality: float = 0.0,
    use_tonal: bool = False,
    min_tonality: float = DEFAULT_MIN_TONALITY,
) -> tuple[str, str]:
    """Return (status_text, hex_color) describing whether the mic hears a whistle or looks muted."""
    if recording:
        return "ISLIK ALGILANDI — Kaydediliyor...", "#15803d"
    if hp_rms >= start_thresh:
        if use_tonal and tonality < min_tonality:
            return f"Ses var ama tonal değil (saflık={tonality:.2f} < {min_tonality:.2f}) — elendi", "#b45309"
        return "ISLIK ALGILANDI!", "#15803d"
    if recent_raw_max < 0.0005:
        return "Sinyal yok / çok kısık (Windows sesi veya gürültü engellemeyi kontrol edin)", "#b91c1c"
    if raw_rms > 0.0030 and hp_rms < raw_rms * 0.35:
        return "Ses geliyor ama 400 Hz+ zayıf (bas gürültü / filtre bastırması olabilir)", "#b45309"
    if recent_raw_max < start_thresh:
        return "Dinleniyor — ortam sessiz (gerekirse eşiği sola çekin)", "#334155"
    return "Dinleniyor — ıslık bekleniyor", "#0f766e"


def list_input_devices() -> tuple[list[tuple[int, str]], int | None]:
    """Query sounddevice input devices and return ([(index, label), ...], default_index)."""
    import sounddevice as sd

    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    default_in = None
    try:
        raw_default = sd.default.device[0]
        if raw_default is not None and int(raw_default) >= 0:
            default_in = int(raw_default)
    except Exception:
        default_in = None

    items: list[tuple[int, str]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        api_idx = int(dev.get("hostapi", 0))
        api_name = hostapis[api_idx]["name"].replace("Windows ", "") if 0 <= api_idx < len(hostapis) else ""
        star = " [varsayılan]" if idx == default_in else ""
        items.append((idx, f"[{idx}] {dev['name']} ({api_name}){star}"))
    return items, default_in


def open_input_stream_with_fallback(sd_module, device_index: int | None, block_sec: float):
    """Try 16 kHz mono capture first; fall back to device default rate if needed."""
    try:
        block_size = max(1, int(round(SAMPLE_RATE * block_sec)))
        stream = sd_module.InputStream(
            device=device_index, samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=block_size
        )
        return stream, SAMPLE_RATE, block_size, False
    except Exception as first_err:
        info = sd_module.query_devices(device_index, kind="input")
        fallback_sr = int(round(float(info.get("default_samplerate", 44100))))
        if fallback_sr == SAMPLE_RATE:
            raise first_err
        block_size = max(1, int(round(fallback_sr * block_sec)))
        stream = sd_module.InputStream(
            device=device_index, samplerate=fallback_sr, channels=1, dtype="float32", blocksize=block_size
        )
        return stream, fallback_sr, block_size, True


class AudioListenerWorker(threading.Thread):
    """Background microphone capture, high-passed RMS + tonal VAD, and SCM-DL inference loop."""

    def __init__(
        self,
        event_queue: queue.Queue,
        stop_event: threading.Event,
        calibrate_event: threading.Event,
        device_index: int | None,
        predictor: WhistlePredictor,
        controller: WhistleController,
        ctrl_lock: threading.Lock,
        settings: dict,
        settings_lock: threading.Lock,
    ):
        super().__init__(daemon=True)
        self.event_queue = event_queue
        self.stop_event = stop_event
        self.calibrate_event = calibrate_event
        self.device_index = device_index
        self.predictor = predictor
        self.controller = controller
        self.ctrl_lock = ctrl_lock
        self.settings = settings
        self.settings_lock = settings_lock

    def _emit(self, kind: str, **payload) -> None:
        self.event_queue.put({"kind": kind, **payload})

    def _run_calibration(self, stream, block_size: int, actual_sr: int, hp_rms_fn) -> None:
        n_blocks = max(1, int(round(CALIBRATE_SEC / BLOCK_SEC)))
        levels = []
        self._emit("log", message="Ortam gürültüsü ölçülüyor (1 sn sessiz durun)...")
        for _ in range(n_blocks):
            if self.stop_event.is_set():
                return
            data, _ = stream.read(block_size)
            x = data[:, 0].astype(np.float64)
            hp_lvl = hp_rms_fn(x)
            raw_lvl = float(np.sqrt(np.mean(x ** 2)))
            tonality, peak_hz = compute_whistle_tonality(x, actual_sr)
            levels.append(hp_lvl)
            self._emit(
                "level",
                raw_rms=raw_lvl,
                hp_rms=hp_lvl,
                recording=False,
                tonality=tonality,
                peak_hz=peak_hz,
            )
        noise_p95 = float(np.percentile(levels, 95))
        suggested = max(0.0150, noise_p95 * 3.5)
        self._emit("calibrated", noise_p95=noise_p95, threshold=suggested)
        self._emit("log", message=f"Kalibrasyon tamam: dip p95={noise_p95:.4f} -> eşik={suggested:.4f}")

    def run(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            self._emit("error", message="sounddevice kurulu değil. Kurmak için: pip install sounddevice")
            return

        try:
            stream, actual_sr, block_size, resampled = open_input_stream_with_fallback(
                sd, self.device_index, BLOCK_SEC
            )
            if resampled:
                self._emit("log", message=f"Mikrofon {actual_sr} Hz açıldı; otomatik 16 kHz'e çevriliyor.")
            else:
                self._emit("log", message=f"Mikrofon açıldı: cihaz={self.device_index}, {actual_sr} Hz mono.")

            sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=actual_sr, output="sos")
            zi = sosfilt_zi(sos) * 0.0

            def hp_rms_fn(chunk_f64: np.ndarray) -> float:
                nonlocal zi
                filtered, zi = sosfilt(sos, chunk_f64, zi=zi)
                return float(np.sqrt(np.mean(filtered ** 2)))

            with stream:
                self._emit("started", sample_rate=actual_sr)
                pre_roll = deque(maxlen=max(1, int(round(PRE_ROLL_SEC / BLOCK_SEC))))
                min_utt_samples = int(round(MIN_UTTERANCE_SEC * actual_sr))
                max_utt_blocks = max(1, int(round(MAX_UTTERANCE_SEC / BLOCK_SEC)))

                recording = False
                silent_blocks = 0
                utt_chunks: list[np.ndarray] = []

                while not self.stop_event.is_set():
                    if self.calibrate_event.is_set():
                        self.calibrate_event.clear()
                        recording, silent_blocks = False, 0
                        utt_chunks.clear()
                        pre_roll.clear()
                        self._run_calibration(stream, block_size, actual_sr, hp_rms_fn)
                        continue

                    data, overflowed = stream.read(block_size)
                    chunk = data[:, 0].copy()
                    chunk_f64 = chunk.astype(np.float64)
                    raw_rms = float(np.sqrt(np.mean(chunk_f64 ** 2)))
                    hp_rms = hp_rms_fn(chunk_f64)
                    tonality, peak_hz = compute_whistle_tonality(chunk_f64, actual_sr)
                    if overflowed:
                        self._emit("log", message="[UYARI] Ses tamponu taştı (buffer overflow).")

                    with self.settings_lock:
                        start_thresh = float(self.settings["vad_start"])
                        silence_end_sec = float(self.settings["silence_end"])
                        use_tonal = bool(self.settings["use_tonal"])
                        min_tonality = float(self.settings["min_tonality"])
                    stop_thresh = start_thresh * 0.55
                    max_silence_blocks = max(1, int(round(silence_end_sec / BLOCK_SEC)))

                    if not recording:
                        pre_roll.append(chunk)
                        is_tonal_ok = (not use_tonal) or (tonality >= min_tonality)
                        if hp_rms >= start_thresh and is_tonal_ok:
                            recording = True
                            silent_blocks = 0
                            utt_chunks = list(pre_roll)
                            pre_roll.clear()
                    else:
                        utt_chunks.append(chunk)
                        silent_blocks = silent_blocks + 1 if hp_rms < stop_thresh else 0
                        if silent_blocks >= max_silence_blocks or len(utt_chunks) >= max_utt_blocks:
                            recording = False
                            audio = np.concatenate(utt_chunks)
                            utt_chunks = []
                            self._emit(
                                "level",
                                raw_rms=raw_rms,
                                hp_rms=hp_rms,
                                recording=False,
                                tonality=tonality,
                                peak_hz=peak_hz,
                            )
                            if audio.size < min_utt_samples:
                                continue

                            audio_16k = resample_to_target(audio, actual_sr, SAMPLE_RATE)
                            res = self.predictor.predict_signal(audio_16k, SAMPLE_RATE)
                            if res is None:
                                self._emit("log", message="Sessiz veya çok kısa parça atlandı.")
                                continue

                            try:
                                with self.ctrl_lock:
                                    msg = self.controller.process_prediction(res["pred_class"], res["confidence"])
                                    armed_now = bool(self.controller.armed)
                            except Exception as act_err:
                                msg = f"[HATA] Tuş komutu gönderilemedi: {act_err}"
                                with self.ctrl_lock:
                                    armed_now = bool(self.controller.armed)

                            self._emit(
                                "prediction",
                                result=res,
                                message=msg,
                                armed=armed_now,
                                peak_in_clip=float(np.max(np.abs(audio))),
                            )
                            continue

                    self._emit(
                        "level",
                        raw_rms=raw_rms,
                        hp_rms=hp_rms,
                        recording=recording,
                        tonality=tonality,
                        peak_hz=peak_hz,
                    )

        except Exception as exc:
            self._emit("error", message=f"Mikrofon hatası: {exc}")
        finally:
            self._emit("stopped")


class WhistleGUI:
    """Tkinter control panel for live microphone testing and whistle-controlled commands."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Fiyu! SCM-DL — Canlı Islık Kontrol Paneli")
        self.root.geometry("980x730")
        self.root.minsize(880, 650)
        self.root.configure(bg="#f1f5f9")

        self.event_queue: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.calibrate_event = threading.Event()
        self.settings_lock = threading.Lock()
        self.ctrl_lock = threading.Lock()
        self.worker: AudioListenerWorker | None = None
        self.predictor: WhistlePredictor | None = None
        self.controller = WhistleController(
            confidence_threshold=0.75, cooldown_sec=1.2, auto_disarm_sec=20.0, dry_run=True, start_armed=False
        )
        self.settings = {
            "vad_start": DEFAULT_VAD_START,
            "silence_end": DEFAULT_SILENCE_END_SEC,
            "use_tonal": True,
            "min_tonality": DEFAULT_MIN_TONALITY,
        }

        self.devices: list[tuple[int, str]] = []
        self.recent_raw_rms: deque[float] = deque(maxlen=40)
        self.recent_hp_max = 0.0
        self.last_hp_rms = 0.0
        self.last_recording = False

        self.config_path_var = tk.StringVar(value=str(DEFAULT_CONFIG))
        self.device_var = tk.StringVar()
        self.vad_var = tk.DoubleVar(value=DEFAULT_VAD_START)
        self.vad_text_var = tk.StringVar(value=f"{DEFAULT_VAD_START:.4f}")
        self.conf_var = tk.DoubleVar(value=0.75)
        self.conf_text_var = tk.StringVar(value="0.75")
        self.cooldown_var = tk.DoubleVar(value=1.2)
        self.cooldown_text_var = tk.StringVar(value="1.2 s")
        self.silence_end_var = tk.DoubleVar(value=DEFAULT_SILENCE_END_SEC)
        self.silence_text_var = tk.StringVar(value=f"{DEFAULT_SILENCE_END_SEC:.2f} s")
        self.use_tonal_var = tk.BooleanVar(value=True)
        self.tonal_var = tk.DoubleVar(value=DEFAULT_MIN_TONALITY)
        self.tonal_text_var = tk.StringVar(value=f"{DEFAULT_MIN_TONALITY:.2f}")
        self.execute_var = tk.BooleanVar(value=False)
        self.start_armed_var = tk.BooleanVar(value=False)
        self.ontop_var = tk.BooleanVar(value=False)

        self.model_status_var = tk.StringVar(value="Model yükleniyor...")
        self.mic_state_var = tk.StringVar(value="Durduruldu — Başlat'a basıp ıslık çalın")
        self.raw_num_var = tk.StringVar(value="0.0000")
        self.hp_num_var = tk.StringVar(value="0.0000 (tepe: 0.0000)")
        self.tonal_num_var = tk.StringVar(value="Islık saflığı (tonalite): 0.00  |  Tepe frekans: - Hz")
        self.pred_main_var = tk.StringVar(value="Henüz algılama yok")
        self.pred_meta_var = tk.StringVar(value="Vuruş: -  |  Aktif süre: -  |  Gecikme: -")
        self.arm_badge_var = tk.StringVar(value="KİLİTLİ (C10 ile aç)")

        self._setup_styles()
        self._build_layout()
        self._refresh_devices()
        self._load_model_async(Path(self.config_path_var.get()))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(POLL_INTERVAL_MS, self._poll_queue)

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TLabel", background="#ffffff", foreground="#0f172a", font=("Segoe UI", 9))
        style.configure("Section.TLabel", background="#ffffff", foreground="#1d4ed8", font=("Segoe UI", 10, "bold"))
        style.configure("Muted.TLabel", background="#ffffff", foreground="#64748b", font=("Segoe UI", 8))
        style.configure("BigPred.TLabel", background="#ffffff", foreground="#0f172a", font=("Segoe UI", 16, "bold"))

    def _make_card(self, parent, **pack_kw) -> tk.Frame:
        card = tk.Frame(
            parent, bg="#ffffff", bd=1, relief="solid",
            highlightbackground="#cbd5e1", highlightthickness=1, padx=12, pady=10,
        )
        card.pack(**pack_kw)
        return card

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, bg="#0f172a", padx=16, pady=10)
        header.pack(fill="x")
        left_h = tk.Frame(header, bg="#0f172a")
        left_h.pack(side="left", fill="x", expand=True)
        tk.Label(
            left_h, text="Fiyu! SCM-DL  •  Canlı Islık Kontrol Paneli",
            bg="#0f172a", fg="#ffffff", font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")
        tk.Label(left_h, textvariable=self.model_status_var, bg="#0f172a", fg="#cbd5e1", font=("Segoe UI", 8)).pack(anchor="w")

        self.arm_badge = tk.Label(
            header, textvariable=self.arm_badge_var, bg="#475569", fg="#ffffff",
            font=("Segoe UI", 9, "bold"), padx=12, pady=6,
        )
        self.arm_badge.pack(side="right", padx=(10, 0))

        body = tk.Frame(self.root, bg="#f1f5f9", padx=12, pady=10)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left_col = tk.Frame(body, bg="#f1f5f9")
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        right_col = tk.Frame(body, bg="#f1f5f9")
        right_col.grid(row=0, column=1, sticky="nsew")

        # 1) Microphone & live meters
        mic_card = self._make_card(left_col, fill="x", pady=(0, 10))
        ttk.Label(mic_card, text="1. Mikrofon & Canlı Seviye Testi", style="Section.TLabel").pack(anchor="w", pady=(0, 6))

        dev_row = tk.Frame(mic_card, bg="#ffffff")
        dev_row.pack(fill="x", pady=(0, 6))
        self.device_combo = ttk.Combobox(dev_row, textvariable=self.device_var, state="readonly")
        self.device_combo.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(dev_row, text="Yenile", width=8, command=self._refresh_devices).pack(side="right")

        btn_row = tk.Frame(mic_card, bg="#ffffff")
        btn_row.pack(fill="x", pady=(0, 8))
        self.start_btn = tk.Button(
            btn_row, text="Başlat", bg="#0f766e", fg="#ffffff", activebackground="#0d9488",
            font=("Segoe UI", 9, "bold"), relief="flat", padx=16, pady=6, command=self._start_listening,
        )
        self.start_btn.pack(side="left", padx=(0, 6))
        self.stop_btn = tk.Button(
            btn_row, text="Durdur", bg="#dc2626", fg="#ffffff", activebackground="#b91c1c",
            font=("Segoe UI", 9, "bold"), relief="flat", padx=16, pady=6, state="disabled", command=self._stop_listening,
        )
        self.stop_btn.pack(side="left", padx=(0, 6))
        self.cal_btn = ttk.Button(btn_row, text="Kalibre Et (1 sn)", state="disabled", command=self._trigger_calibration)
        self.cal_btn.pack(side="left", padx=(0, 6))
        ttk.Button(btn_row, text="Kilit Aç / Kapat", command=self._toggle_arm_manual).pack(side="left")

        self.mic_state_label = tk.Label(
            mic_card, textvariable=self.mic_state_var, bg="#f8fafc", fg="#334155",
            font=("Segoe UI", 9, "bold"), anchor="w", padx=8, pady=5, bd=1, relief="solid",
        )
        self.mic_state_label.pack(fill="x", pady=(0, 8))

        raw_hdr = tk.Frame(mic_card, bg="#ffffff")
        raw_hdr.pack(fill="x")
        ttk.Label(raw_hdr, text="Ham Giriş (RMS — tüm frekanslar)").pack(side="left")
        ttk.Label(raw_hdr, textvariable=self.raw_num_var, style="Muted.TLabel").pack(side="right")
        self.raw_canvas = tk.Canvas(mic_card, height=18, bg="#e2e8f0", highlightthickness=0)
        self.raw_canvas.pack(fill="x", pady=(2, 6))

        hp_hdr = tk.Frame(mic_card, bg="#ffffff")
        hp_hdr.pack(fill="x")
        ttk.Label(hp_hdr, text="Islık Bandı (400 Hz+ RMS)  —  kırmızı çizgi = eşik").pack(side="left")
        ttk.Label(hp_hdr, textvariable=self.hp_num_var, style="Muted.TLabel").pack(side="right")
        self.hp_canvas = tk.Canvas(mic_card, height=24, bg="#e2e8f0", highlightthickness=0)
        self.hp_canvas.pack(fill="x", pady=(2, 2))

        ttk.Label(mic_card, textvariable=self.tonal_num_var, style="Muted.TLabel").pack(anchor="e", pady=(0, 4))

        ttk.Label(
            mic_card,
            text="Islık çubuğu kırmızı çizgiyi geçmiyorsa eşiği sola kaydırın. Hiç oynamıyorsa Windows Ses > Giriş > Ses geliştirmelerini kapatın.",
            style="Muted.TLabel", wraplength=520,
        ).pack(anchor="w")

        # 2) Settings & safety controls
        cfg_card = self._make_card(left_col, fill="x", pady=(0, 10))
        ttk.Label(cfg_card, text="2. Algılama ve Güvenlik Ayarları", style="Section.TLabel").pack(anchor="w", pady=(0, 6))

        grid = tk.Frame(cfg_card, bg="#ffffff")
        grid.pack(fill="x")
        grid.columnconfigure(1, weight=1)
        sliders = [
            ("Algılama eşiği (VAD):", self.vad_var, self.vad_text_var, 0.001, 0.060, self._on_vad_change),
            ("Güven eşiği:", self.conf_var, self.conf_text_var, 0.40, 0.95, self._on_conf_change),
            ("Bekleme süresi (Cooldown):", self.cooldown_var, self.cooldown_text_var, 0.0, 3.0, self._on_cooldown_change),
            ("Bitiş sessizliği:", self.silence_end_var, self.silence_text_var, 0.30, 1.20, self._on_silence_change),
            ("Islık saflığı (Tonal):", self.tonal_var, self.tonal_text_var, 0.20, 0.85, self._on_tonal_change),
        ]
        for row_i, (label, var, text_var, frm, to, cmd) in enumerate(sliders):
            ttk.Label(grid, text=label).grid(row=row_i, column=0, sticky="w", padx=(0, 8), pady=3)
            ttk.Scale(grid, from_=frm, to=to, variable=var, command=cmd).grid(row=row_i, column=1, sticky="ew", padx=(0, 8), pady=3)
            ttk.Label(grid, textvariable=text_var, width=8, anchor="e").grid(row=row_i, column=2, sticky="e", pady=3)

        chk_row = tk.Frame(cfg_card, bg="#ffffff")
        chk_row.pack(fill="x", pady=(8, 4))
        ttk.Checkbutton(
            chk_row, text="Gerçek Tuş Gönder (EXECUTE) — kapalıyken sadece DRY-RUN",
            variable=self.execute_var, command=self._on_execute_toggle,
        ).pack(anchor="w")

        chk_row2 = tk.Frame(cfg_card, bg="#ffffff")
        chk_row2.pack(fill="x")
        ttk.Checkbutton(chk_row2, text="Kilit açık başlat (C10 beklemeden)", variable=self.start_armed_var).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(chk_row2, text="Pencereyi üstte tut", variable=self.ontop_var, command=self._on_ontop_toggle).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(chk_row2, text="Tonal ıslık filtresi aktif", variable=self.use_tonal_var, command=self._on_tonal_toggle).pack(side="left")

        model_row = tk.Frame(cfg_card, bg="#ffffff")
        model_row.pack(fill="x", pady=(8, 0))
        ttk.Label(model_row, text="Model JSON:").pack(side="left", padx=(0, 6))
        ttk.Entry(model_row, textvariable=self.config_path_var).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(model_row, text="Seç...", width=7, command=self._browse_model).pack(side="right")

        # 3) Prediction output
        pred_card = self._make_card(left_col, fill="both", expand=True)
        ttk.Label(pred_card, text="3. Son Tahmin (SCM-DL)", style="Section.TLabel").pack(anchor="w", pady=(0, 4))
        ttk.Label(pred_card, textvariable=self.pred_main_var, style="BigPred.TLabel").pack(anchor="w")
        ttk.Label(pred_card, textvariable=self.pred_meta_var, style="Muted.TLabel").pack(anchor="w", pady=(2, 8))

        self.top3_rows: list[tuple[tk.StringVar, ttk.Progressbar, tk.StringVar]] = []
        for idx in range(3):
            row = tk.Frame(pred_card, bg="#ffffff")
            row.pack(fill="x", pady=2)
            lbl_v = tk.StringVar(value=f"{idx + 1}. -")
            pct_v = tk.StringVar(value="%0.0")
            ttk.Label(row, textvariable=lbl_v, width=22, anchor="w").pack(side="left")
            bar = ttk.Progressbar(row, orient="horizontal", mode="determinate", maximum=100)
            bar.pack(side="left", fill="x", expand=True, padx=6)
            ttk.Label(row, textvariable=pct_v, width=6, anchor="e").pack(side="right")
            self.top3_rows.append((lbl_v, bar, pct_v))

        # Right top: command reference
        cmd_card = self._make_card(right_col, fill="x", pady=(0, 10))
        ttk.Label(cmd_card, text="Komut Protokolü (C01–C10)", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        tree = ttk.Treeview(cmd_card, columns=("code", "pattern", "action"), show="headings", height=10)
        tree.heading("code", text="Kod")
        tree.heading("pattern", text="Desen")
        tree.heading("action", text="İşlev")
        tree.column("code", width=46, anchor="center")
        tree.column("pattern", width=78, anchor="center")
        tree.column("action", width=185, anchor="w")
        for code in sorted(COMMAND_MAP.keys()):
            tree.insert("", "end", values=(code, COMMAND_PATTERNS.get(code, "-"), COMMAND_LABELS_TR.get(code, COMMAND_MAP[code])))
        tree.pack(fill="x")

        # Right bottom: log
        log_card = self._make_card(right_col, fill="both", expand=True)
        log_hdr = tk.Frame(log_card, bg="#ffffff")
        log_hdr.pack(fill="x", pady=(0, 4))
        ttk.Label(log_hdr, text="Olay Kaydı (Log)", style="Section.TLabel").pack(side="left")
        ttk.Button(log_hdr, text="Temizle", width=8, command=self._clear_log).pack(side="right")

        log_wrap = tk.Frame(log_card, bg="#ffffff")
        log_wrap.pack(fill="both", expand=True)
        self.log_text = tk.Text(
            log_wrap, wrap="word", height=12, bg="#0f172a", fg="#e2e8f0",
            font=("Consolas", 8), relief="flat", state="disabled", padx=8, pady=6,
        )
        scroll = ttk.Scrollbar(log_wrap, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        ttk.Label(
            self.root,
            text="Bu pencere açık kaldığı sürece (arkada veya küçültülmüş olsa bile) mikrofonu dinler; EXECUTE açıksa odaktaki uygulamaya tuş gönderir.",
            background="#e2e8f0", foreground="#334155", font=("Segoe UI", 8), anchor="center", padding=4,
        ).pack(fill="x", side="bottom")

    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _refresh_devices(self) -> None:
        try:
            items, default_idx = list_input_devices()
        except Exception as exc:
            self.devices = []
            self.device_combo["values"] = []
            self.device_var.set("")
            self._append_log(f"Mikrofon listesi alınamadı: {exc}")
            return

        self.devices = items
        self.device_combo["values"] = [lbl for _, lbl in items]
        if items:
            sel = next((i for i, (dev_i, _) in enumerate(items) if dev_i == default_idx), 0)
            self.device_combo.current(sel)
        else:
            self.device_var.set("")
            self._append_log("Hiç giriş mikrofonu bulunamadı.")

    def _selected_device_index(self) -> int | None:
        pos = self.device_combo.current()
        return self.devices[pos][0] if 0 <= pos < len(self.devices) else None

    def _load_model_async(self, config_path: Path) -> None:
        self.model_status_var.set(f"Model yükleniyor: {config_path.name} ...")
        self.start_btn.configure(state="disabled")

        def loader():
            try:
                pred = WhistlePredictor(config_path=config_path)
                # Warm up librosa/Numba + PyTorch once so the first live whistle avoids cold-start lag
                t = np.arange(int(SAMPLE_RATE * 0.6), dtype=np.float32) / SAMPLE_RATE
                warm = pred.predict_signal((0.3 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32), SAMPLE_RATE)
                self.event_queue.put({"kind": "model_loaded", "predictor": pred, "warm_ms": warm["latency_ms"] if warm else 0.0})
            except Exception as exc:
                self.event_queue.put({"kind": "model_error", "message": str(exc)})

        threading.Thread(target=loader, daemon=True).start()

    def _browse_model(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            messagebox.showinfo("Bilgi", "Model değiştirmeden önce dinlemeyi durdurun.")
            return
        chosen = filedialog.askopenfilename(
            title="SCM-DL Config JSON seç",
            initialdir="checkpoints" if Path("checkpoints").exists() else ".",
            filetypes=[("JSON Config", "*.json"), ("All files", "*.*")],
        )
        if chosen:
            self.config_path_var.set(chosen)
            self._load_model_async(Path(chosen))

    def _on_vad_change(self, _value=None) -> None:
        val = float(self.vad_var.get())
        self.vad_text_var.set(f"{val:.4f}")
        with self.settings_lock:
            self.settings["vad_start"] = val
        bar_col = "#15803d" if (self.last_recording or self.last_hp_rms >= val) else "#0f766e"
        self._draw_meter(self.hp_canvas, self.last_hp_rms, bar_col, threshold=val)

    def _on_conf_change(self, _value=None) -> None:
        val = float(self.conf_var.get())
        self.conf_text_var.set(f"{val:.2f}")
        with self.ctrl_lock:
            self.controller.conf_threshold = val

    def _on_cooldown_change(self, _value=None) -> None:
        val = float(self.cooldown_var.get())
        self.cooldown_text_var.set(f"{val:.1f} s")
        with self.ctrl_lock:
            self.controller.cooldown_sec = val

    def _on_silence_change(self, _value=None) -> None:
        val = float(self.silence_end_var.get())
        self.silence_text_var.set(f"{val:.2f} s")
        with self.settings_lock:
            self.settings["silence_end"] = val

    def _on_tonal_change(self, _value=None) -> None:
        val = float(self.tonal_var.get())
        self.tonal_text_var.set(f"{val:.2f}")
        with self.settings_lock:
            self.settings["min_tonality"] = val

    def _on_tonal_toggle(self) -> None:
        enabled = bool(self.use_tonal_var.get())
        with self.settings_lock:
            self.settings["use_tonal"] = enabled
        self._append_log("Tonal ıslık filtresi: " + ("AÇIK" if enabled else "KAPALI"))

    def _on_execute_toggle(self) -> None:
        live = bool(self.execute_var.get())
        with self.ctrl_lock:
            self.controller.dry_run = not live
        self._append_log("Mod değişti: " + ("GERÇEK TUŞ GÖNDERİMİ (EXECUTE)" if live else "DRY-RUN (tuş gönderilmez)"))

    def _on_ontop_toggle(self) -> None:
        self.root.attributes("-topmost", bool(self.ontop_var.get()))

    def _toggle_arm_manual(self) -> None:
        with self.ctrl_lock:
            self.controller.armed = not self.controller.armed
            armed_now = self.controller.armed
            if armed_now:
                self.controller.last_exec_time = time.monotonic()
        self._append_log("Sistem elle açıldı (ARMED)." if armed_now else "Sistem elle kilitlendi (DISARMED).")
        self._update_arm_badge(armed_now)

    def _update_arm_badge(self, armed: bool) -> None:
        if armed:
            self.arm_badge_var.set("AÇIK (ARMED) — Komut aktif")
            self.arm_badge.configure(bg="#15803d")
        else:
            self.arm_badge_var.set("KİLİTLİ (C10 ile aç)")
            self.arm_badge.configure(bg="#475569")

    def _start_listening(self) -> None:
        if self.predictor is None:
            messagebox.showwarning("Model Hazır Değil", "Önce modelin yüklenmesini bekleyin.")
            return
        if self.worker is not None and self.worker.is_alive():
            return

        with self.ctrl_lock:
            self.controller.conf_threshold = float(self.conf_var.get())
            self.controller.cooldown_sec = float(self.cooldown_var.get())
            self.controller.dry_run = not bool(self.execute_var.get())
            self.controller.armed = bool(self.start_armed_var.get())
            self.controller.last_exec_time = time.monotonic() if self.controller.armed else 0.0
            armed_now = self.controller.armed
        self._update_arm_badge(armed_now)

        self.recent_raw_rms.clear()
        self.recent_hp_max = 0.0
        self.last_hp_rms = 0.0
        self.last_recording = False
        self.stop_event.clear()
        self.calibrate_event.clear()

        self.worker = AudioListenerWorker(
            event_queue=self.event_queue,
            stop_event=self.stop_event,
            calibrate_event=self.calibrate_event,
            device_index=self._selected_device_index(),
            predictor=self.predictor,
            controller=self.controller,
            ctrl_lock=self.ctrl_lock,
            settings=self.settings,
            settings_lock=self.settings_lock,
        )
        self.worker.start()

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.cal_btn.configure(state="normal")
        self.device_combo.configure(state="disabled")

    def _stop_listening(self) -> None:
        self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.cal_btn.configure(state="disabled")

    def _trigger_calibration(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.calibrate_event.set()

    def _draw_meter(self, canvas: tk.Canvas, value: float, fill_color: str, threshold: float | None = None) -> None:
        w = max(canvas.winfo_width(), 200)
        h = max(canvas.winfo_height(), 16)
        canvas.delete("all")
        bar_w = int(w * min(1.0, max(0.0, value / METER_MAX_RMS)))
        if bar_w > 0:
            canvas.create_rectangle(0, 0, bar_w, h, fill=fill_color, width=0)
        if threshold is not None:
            tx = int(w * min(1.0, max(0.0, threshold / METER_MAX_RMS)))
            canvas.create_line(tx, 0, tx, h, fill="#dc2626", width=2)

    def _poll_queue(self) -> None:
        latest_level = None
        while True:
            try:
                ev = self.event_queue.get_nowait()
            except queue.Empty:
                break

            kind = ev["kind"]
            if kind == "model_loaded":
                self.predictor = ev["predictor"]
                cfg = self.predictor.cfg
                self.model_status_var.set(
                    f"Model hazır: {self.predictor.weights_path.name} ({cfg.get('selector')}, k={cfg.get('k')}) | ısınma: {ev['warm_ms']:.0f} ms"
                )
                self.start_btn.configure(state="normal")
                self._append_log(f"SCM-DL yüklendi: {self.predictor.weights_path}")
            elif kind == "model_error":
                self.model_status_var.set("Model yüklenemedi")
                self._append_log(f"[HATA] Model yüklenemedi: {ev['message']}")
                messagebox.showerror("Model Hatası", ev["message"])
            elif kind == "started":
                self.mic_state_var.set("Dinleniyor — mikrofona ıslık çalıp çubuğu izleyin")
            elif kind == "level":
                latest_level = ev
            elif kind == "calibrated":
                thr = float(ev["threshold"])
                self.vad_var.set(min(0.060, max(0.001, thr)))
                self.vad_text_var.set(f"{thr:.4f}")
                with self.settings_lock:
                    self.settings["vad_start"] = thr
                self.recent_hp_max = 0.0
            elif kind == "prediction":
                res = ev["result"]
                cls_id, conf = res["pred_class"], res["confidence"]
                label = COMMAND_LABELS_TR.get(cls_id, COMMAND_MAP.get(cls_id, cls_id))
                self.pred_main_var.set(f"{cls_id} → {label}  (%{conf * 100:.1f})")
                self.pred_meta_var.set(
                    f"Vuruş: {res['burst_count']}  |  Aktif süre: {res['active_dur_sec']:.2f} s  |  "
                    f"Gecikme: {res['latency_ms']:.1f} ms  |  Tepe genlik: {ev['peak_in_clip']:.3f}"
                )
                for idx, (lbl_v, bar, pct_v) in enumerate(self.top3_rows):
                    if idx < len(res["top3"]):
                        c_i, p_i = res["top3"][idx]
                        lbl_v.set(f"{idx + 1}. {c_i} ({COMMAND_MAP.get(c_i, c_i)})")
                        bar["value"] = p_i * 100.0
                        pct_v.set(f"%{p_i * 100:.1f}")
                    else:
                        lbl_v.set(f"{idx + 1}. -")
                        bar["value"] = 0
                        pct_v.set("%0.0")
                self._update_arm_badge(bool(ev["armed"]))
                self._append_log(f"{ev['message']}  [{res['latency_ms']:.1f} ms, vuruş={res['burst_count']}]")
            elif kind == "log":
                self._append_log(ev["message"])
            elif kind == "error":
                self._append_log(f"[HATA] {ev['message']}")
                self.mic_state_var.set(ev["message"])
                self.mic_state_label.configure(fg="#b91c1c")
                messagebox.showerror("Mikrofon Hatası", ev["message"])
            elif kind == "stopped":
                self.start_btn.configure(state="normal" if self.predictor else "disabled")
                self.stop_btn.configure(state="disabled")
                self.cal_btn.configure(state="disabled")
                self.device_combo.configure(state="readonly")
                self.mic_state_var.set("Durduruldu")
                self.mic_state_label.configure(fg="#334155")

        if latest_level is not None:
            raw_r = float(latest_level["raw_rms"])
            hp_r = float(latest_level["hp_rms"])
            rec = bool(latest_level["recording"])
            tonal_val = float(latest_level.get("tonality", 0.0))
            peak_hz = float(latest_level.get("peak_hz", 0.0))
            self.last_hp_rms = hp_r
            self.last_recording = rec
            self.recent_raw_rms.append(raw_r)
            if hp_r > self.recent_hp_max:
                self.recent_hp_max = hp_r
            with self.settings_lock:
                thr = float(self.settings["vad_start"])
                use_tonal = bool(self.settings["use_tonal"])
                min_tonality = float(self.settings["min_tonality"])
            recent_max = max(self.recent_raw_rms) if self.recent_raw_rms else 0.0
            status_txt, status_col = classify_mic_signal(
                raw_r, hp_r, recent_max, thr, rec,
                tonality=tonal_val, use_tonal=use_tonal, min_tonality=min_tonality,
            )
            self.mic_state_var.set(status_txt)
            self.mic_state_label.configure(fg=status_col)
            self.raw_num_var.set(f"{raw_r:.4f} (son 2s tepe: {recent_max:.4f})")
            self.hp_num_var.set(f"{hp_r:.4f} (tepe: {self.recent_hp_max:.4f})")
            self.tonal_num_var.set(f"Islık saflığı (tonalite): {tonal_val:.2f}  |  Tepe frekans: {peak_hz:.0f} Hz")
            self._draw_meter(self.raw_canvas, raw_r, "#3b82f6")
            self._draw_meter(self.hp_canvas, hp_r, "#15803d" if (rec or hp_r >= thr) else "#0f766e", threshold=thr)

        auto_disarmed = False
        now = time.monotonic()
        with self.ctrl_lock:
            if (
                self.controller.armed
                and self.controller.auto_disarm_sec > 0
                and self.controller.last_exec_time > 0
                and (now - self.controller.last_exec_time) >= self.controller.auto_disarm_sec
            ):
                self.controller.armed = False
                auto_disarmed = True
        if auto_disarmed:
            self._update_arm_badge(False)
            self._append_log("Hareketsizlik süresi dolduğu için otomatik kilitlendi (DISARMED).")

        self.root.after(POLL_INTERVAL_MS, self._poll_queue)

    def _on_close(self) -> None:
        self.stop_event.set()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=1.0)
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    WhistleGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()