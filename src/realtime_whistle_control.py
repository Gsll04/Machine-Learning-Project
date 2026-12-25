import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfilt, sosfilt_zi

# Allow running either as `python src/realtime_whistle_control.py` or `python -m src.realtime_whistle_control`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import HIGHPASS_HZ, SAMPLE_RATE, extract_features_from_signal
from train_scmdl import SCMDL

DEFAULT_CONFIG = Path("checkpoints/scmdl_unseen_user_anova_k50_config.json")

COMMAND_MAP = {
    "C01": "Volume Up",
    "C02": "Volume Down",
    "C03": "Play / Pause",
    "C04": "Next",
    "C05": "Previous",
    "C06": "Scroll Up",
    "C07": "Scroll Down",
    "C08": "Left",
    "C09": "Right",
    "C10": "Enter / Select",
}

# Keyboard / media action mapping used only when --execute is explicitly passed
PYAUTOGUI_KEYS = {
    "C01": ("press", "volumeup"),
    "C02": ("press", "volumedown"),
    "C03": ("press", "playpause"),
    "C04": ("press", "nexttrack"),
    "C05": ("press", "prevtrack"),
    "C06": ("scroll", 300),
    "C07": ("scroll", -300),
    "C08": ("press", "left"),
    "C09": ("press", "right"),
    "C10": ("press", "enter"),
}


def resolve_weights_path(config_path: Path, weights_path: Path | None) -> Path:
    if weights_path is not None:
        return weights_path
    name = config_path.name
    if name.endswith("_config.json"):
        return config_path.with_name(name[: -len("_config.json")] + ".pt")
    return config_path.with_suffix(".pt")


class WhistlePredictor:
    """Loads a saved SCM-DL checkpoint and runs full signal -> feature -> class inference."""

    def __init__(self, config_path: Path, weights_path: Path | None = None, device: str = "cpu"):
        if not config_path.exists():
            raise FileNotFoundError(
                f"Config not found: {config_path}. Run `python src/train_scmdl.py` first."
            )
        w_path = resolve_weights_path(config_path, weights_path)
        if not w_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {w_path}. Pass --weights or run `python src/train_scmdl.py`."
            )

        self.cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.device = torch.device(device)
        self.classes: list[str] = list(self.cfg["classes"])
        self.feature_cols_all: list[str] = list(self.cfg["feature_cols_all"])
        self.selected_indices = np.array(self.cfg["selected_indices"], dtype=np.int64)
        self.scaler_mean = np.array(self.cfg["scaler_mean"], dtype=np.float32)
        raw_scale = np.array(self.cfg["scaler_scale"], dtype=np.float32)
        self.scaler_scale = np.where(raw_scale == 0.0, 1.0, raw_scale)

        self.model = SCMDL(
            branch_indices=self.cfg["branch_indices"],
            num_classes=len(self.classes),
            dropout=float(self.cfg.get("dropout", 0.3)),
        ).to(self.device)
        state = torch.load(w_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.config_path = config_path
        self.weights_path = w_path

    def predict_signal(self, raw_signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict | None:
        """Extract features, scale/select with train stats, and return prediction + latency."""
        t0 = time.perf_counter()
        feat_dict = extract_features_from_signal(raw_signal, sample_rate)
        if feat_dict is None:
            return None

        missing = [c for c in self.feature_cols_all if c not in feat_dict]
        if missing:
            raise ValueError(
                f"Feature mismatch with checkpoint ({len(missing)} missing, e.g. {missing[:5]}). "
                "Re-run features.py and train_scmdl.py so live and training features match."
            )

        x_raw = np.array([feat_dict[c] for c in self.feature_cols_all], dtype=np.float32)
        x_scaled = (x_raw - self.scaler_mean) / self.scaler_scale
        x_sel = x_scaled[self.selected_indices][None, :]

        with torch.no_grad():
            logits = self.model(torch.from_numpy(x_sel).to(self.device))
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_order = np.argsort(probs)[::-1]
        best_idx = int(top_order[0])
        top3 = [(self.classes[int(i)], float(probs[int(i)])) for i in top_order[:3]]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pred_class": self.classes[best_idx],
            "confidence": float(probs[best_idx]),
            "top3": top3,
            "latency_ms": elapsed_ms,
            "burst_count": int(feat_dict.get("burst_count", 0)),
            "active_dur_sec": float(feat_dict.get("active_duration_sec", 0.0)),
        }


def execute_os_action(pred_class: str) -> str:
    """Trigger the mapped keyboard/media action via PyAutoGUI (imported lazily)."""
    if pred_class not in PYAUTOGUI_KEYS:
        return f"no key mapping for {pred_class}"
    try:
        import pyautogui
    except ImportError as exc:
        raise RuntimeError(
            "PyAutoGUI is required for --execute mode. Install with: pip install pyautogui"
        ) from exc

    pyautogui.FAILSAFE = True
    kind, value = PYAUTOGUI_KEYS[pred_class]
    if kind == "press":
        pyautogui.press(value)
        return f"press({value})"
    pyautogui.scroll(value)
    return f"scroll({value})"


class WhistleController:
    """Safety wrapper enforcing activation mode, confidence threshold, cooldown, and auto-disarm."""

    def __init__(
        self,
        confidence_threshold: float = 0.75,
        cooldown_sec: float = 1.2,
        auto_disarm_sec: float = 20.0,
        dry_run: bool = True,
        start_armed: bool = False,
    ):
        self.conf_threshold = confidence_threshold
        self.cooldown_sec = cooldown_sec
        self.auto_disarm_sec = auto_disarm_sec
        self.dry_run = dry_run
        self.armed = start_armed
        self.last_exec_time = 0.0

    def process_prediction(self, pred_class: str, confidence: float, now: float | None = None) -> str:
        ts = time.monotonic() if now is None else now

        # Safety 4: Auto-disarm after prolonged inactivity
        if (
            self.armed
            and self.auto_disarm_sec > 0
            and self.last_exec_time > 0
            and (ts - self.last_exec_time) >= self.auto_disarm_sec
        ):
            self.armed = False

        # Safety 1: Activation mode (whistle C10 to arm)
        if not self.armed:
            if pred_class == "C10" and confidence >= self.conf_threshold:
                self.armed = True
                self.last_exec_time = ts
                return f"[ARMED] Activation enabled by C10 (conf={confidence:.2f})."
            return f"[IGNORED] Disarmed / waiting for C10 (pred={pred_class}, conf={confidence:.2f})."

        # Safety 2: Confidence threshold
        if confidence < self.conf_threshold:
            return (
                f"[REJECTED] Low confidence (pred={pred_class}, "
                f"conf={confidence:.2f} < {self.conf_threshold:.2f})."
            )

        # Safety 3: Cooldown between commands
        if self.last_exec_time > 0 and (ts - self.last_exec_time) < self.cooldown_sec:
            remaining = self.cooldown_sec - (ts - self.last_exec_time)
            return f"[COOLDOWN] Ignored {pred_class} ({remaining:.2f}s remaining)."

        self.last_exec_time = ts
        action = COMMAND_MAP.get(pred_class, "Unknown")
        if self.dry_run:
            return f"[DRY-RUN] {pred_class} -> {action} (conf={confidence:.2f})"

        exec_info = execute_os_action(pred_class)
        return f"[EXEC] {pred_class} -> {action} [{exec_info}] (conf={confidence:.2f})"


def run_self_test(ctrl: WhistleController) -> None:
    """Verify activation, low-confidence rejection, cooldown, command execution, and auto-disarm."""
    print("=== Controller Safety Self-Test (simulated stream) ===")
    t0 = 100.0
    events = [
        (0.0, "C01", 0.90),   # ignored (disarmed)
        (0.3, "C10", 0.88),   # arms system
        (1.6, "C01", 0.55),   # rejected (low confidence)
        (1.9, "C01", 0.92),   # executes Volume Up
        (2.4, "C02", 0.95),   # blocked by cooldown (0.5s < 1.2s)
        (3.5, "C03", 0.86),   # executes Play / Pause
        (30.0, "C04", 0.91),  # ignored after auto-disarm timeout
    ]
    for offset, cls_id, conf in events:
        print(f"  t={offset:4.1f}s -> {ctrl.process_prediction(cls_id, conf, now=t0 + offset)}")


def run_wav_mode(predictor: WhistlePredictor, ctrl: WhistleController, wav_paths: list[Path]) -> None:
    """Run the real extraction + SCM-DL + safety pipeline on one or more WAV files."""
    import librosa

    for wav_path in wav_paths:
        if not wav_path.exists():
            print(f"[SKIP] File not found: {wav_path}")
            continue
        raw_signal, sr = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
        res = predictor.predict_signal(raw_signal, sr)
        if res is None:
            print(f"[SKIP] Empty or silent clip: {wav_path.name}")
            continue
        top3_str = ", ".join(f"{c}:{p:.2f}" for c, p in res["top3"])
        msg = ctrl.process_prediction(res["pred_class"], res["confidence"])
        print(
            f"{wav_path.name:28s} | bursts={res['burst_count']} act={res['active_dur_sec']:.2f}s "
            f"| {res['latency_ms']:5.1f} ms | top3=[{top3_str}] | {msg}"
        )


def run_mic_mode(
    predictor: WhistlePredictor,
    ctrl: WhistleController,
    calibrate_sec: float = 1.0,
    rms_start: float | None = None,
    silence_end_sec: float = 0.65,
    min_utterance_sec: float = 0.25,
    max_utterance_sec: float = 4.0,
    block_sec: float = 0.05,
) -> None:
    """Capture 16 kHz mono audio, segment whistle commands via high-passed RMS VAD, and classify."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is required for --mic mode. Install with: pip install sounddevice"
        ) from exc

    block_size = int(round(SAMPLE_RATE * block_sec))
    sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=SAMPLE_RATE, output="sos")
    zi_template = sosfilt_zi(sos)
    zi = zi_template * 0.0

    def hp_rms(chunk: np.ndarray) -> float:
        nonlocal zi
        filtered, zi = sosfilt(sos, chunk.astype(np.float64), zi=zi)
        return float(np.sqrt(np.mean(filtered ** 2)))

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=block_size) as stream:
        if rms_start is None:
            print(f"Calibrating room noise for {calibrate_sec:.1f}s (stay quiet)...")
            noise_levels = []
            for _ in range(max(1, int(round(calibrate_sec / block_sec)))):
                data, _ = stream.read(block_size)
                noise_levels.append(hp_rms(data[:, 0]))
            noise_p95 = float(np.percentile(noise_levels, 95))
            start_thresh = max(0.015, noise_p95 * 3.5)
        else:
            start_thresh = rms_start
        stop_thresh = start_thresh * 0.55

        mode_label = "DRY-RUN" if ctrl.dry_run else "LIVE EXECUTE"
        state_label = "ARMED" if ctrl.armed else "DISARMED (whistle C10 to arm)"
        print(
            f"Listening on mic (16 kHz mono) | mode={mode_label} | state={state_label}\n"
            f"  VAD start={start_thresh:.4f}, stop={stop_thresh:.4f}, end_silence={silence_end_sec:.2f}s | Ctrl+C to quit."
        )

        pre_roll = deque(maxlen=max(1, int(round(0.30 / block_sec))))
        max_silence_blocks = max(1, int(round(silence_end_sec / block_sec)))
        max_utt_blocks = max(1, int(round(max_utterance_sec / block_sec)))
        min_utt_samples = int(round(min_utterance_sec * SAMPLE_RATE))

        recording = False
        silent_blocks = 0
        utt_chunks: list[np.ndarray] = []

        try:
            while True:
                data, overflowed = stream.read(block_size)
                chunk = data[:, 0].copy()
                level = hp_rms(chunk)
                if overflowed:
                    print("[WARN] Audio input buffer overflowed.")

                if not recording:
                    pre_roll.append(chunk)
                    if level >= start_thresh:
                        recording = True
                        silent_blocks = 0
                        utt_chunks = list(pre_roll)
                        pre_roll.clear()
                else:
                    utt_chunks.append(chunk)
                    silent_blocks = silent_blocks + 1 if level < stop_thresh else 0
                    if silent_blocks >= max_silence_blocks or len(utt_chunks) >= max_utt_blocks:
                        recording = False
                        audio = np.concatenate(utt_chunks)
                        utt_chunks = []
                        if audio.size < min_utt_samples:
                            continue

                        res = predictor.predict_signal(audio, SAMPLE_RATE)
                        if res is None:
                            continue
                        top3_str = ", ".join(f"{c}:{p:.2f}" for c, p in res["top3"])
                        msg = ctrl.process_prediction(res["pred_class"], res["confidence"])
                        print(
                            f"  bursts={res['burst_count']} act={res['active_dur_sec']:.2f}s "
                            f"| {res['latency_ms']:5.1f} ms | top3=[{top3_str}] | {msg}"
                        )
        except KeyboardInterrupt:
            print("\nStopped listening.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fiyu! SCM-DL real-time whistle control pipeline")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--cooldown", type=float, default=1.2)
    parser.add_argument("--auto-disarm", type=float, default=20.0, help="Seconds of inactivity before disarm (0=off)")
    parser.add_argument("--start-armed", action="store_true", help="Start armed (skips initial C10 activation)")
    parser.add_argument("--execute", action="store_true", help="Send real OS commands via PyAutoGUI instead of dry-run")
    parser.add_argument("--mic", action="store_true", help="Run live microphone loop via sounddevice")
    parser.add_argument("--calibrate-sec", type=float, default=1.0)
    parser.add_argument("--rms-start", type=float, default=None, help="Manual high-passed RMS VAD start threshold")
    parser.add_argument("--silence-end", type=float, default=0.65, help="Trailing silence seconds to close a command")
    parser.add_argument("--wav", type=Path, nargs="+", default=None, help="Test real inference on one or more WAV files")
    parser.add_argument("--self-test", action="store_true", help="Run simulated controller safety test")
    args = parser.parse_args()

    ctrl = WhistleController(
        confidence_threshold=args.threshold,
        cooldown_sec=args.cooldown,
        auto_disarm_sec=args.auto_disarm,
        dry_run=not args.execute,
        start_armed=args.start_armed,
    )

    if args.self_test or (not args.mic and not args.wav):
        run_self_test(ctrl)
        if not args.mic and not args.wav:
            print("\nTip: use --wav <file.wav> to test real SCM-DL inference or --mic for live control.")
        return

    predictor = WhistlePredictor(config_path=args.config, weights_path=args.weights)
    print(
        f"Loaded model: {predictor.weights_path} | selector={predictor.cfg.get('selector')} "
        f"k={predictor.cfg.get('k')} | classes={len(predictor.classes)}"
    )

    if args.wav:
        run_wav_mode(predictor, ctrl, args.wav)
    if args.mic:
        run_mic_mode(
            predictor,
            ctrl,
            calibrate_sec=args.calibrate_sec,
            rms_start=args.rms_start,
            silence_end_sec=args.silence_end,
        )


if __name__ == "__main__":
    main()