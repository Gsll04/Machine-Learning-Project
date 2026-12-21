import argparse
import json
import subprocess
import time
from pathlib import Path
import joblib
import librosa
import numpy as np
import sounddevice as sd
import torch
import torch.nn as nn

COMMAND_MAP = {
    "C01": "echo 'CMD C01'",
    "C02": "echo 'CMD C02'",
    "C03": "echo 'CMD C03'",
    "C04": "echo 'CMD C04'",
    "C05": "echo 'CMD C05'",
    "C06": "echo 'CMD C06'",
    "C07": "echo 'CMD C07'",
    "C08": "echo 'CMD C08'",
    "C09": "echo 'CMD C09'",
    "C10": "echo 'CMD C10'",
}

class SCMDL(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.branch1 = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.3))
        self.branch2 = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.3))
        self.branch3 = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.3))
        merged_dim = 64 + 64 + 128
        self.head = nn.Sequential(
            nn.Linear(merged_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        h = torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=-1)
        return self.head(h)

def extract_all_features(y: np.ndarray, sr: int = 16000) -> dict:
    y = y.astype(np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != 16000:
        y = librosa.resample(y=y, orig_sr=sr, target_sr=16000)
        sr = 16000

    raw_dur = float(len(y) / sr) if len(y) > 0 else 0.0
    y_trim, _ = librosa.effects.trim(y, top_db=25)
    if y_trim.size < int(0.05 * sr):
        y_trim = y
    trim_dur = float(len(y_trim) / sr) if len(y_trim) > 0 else 0.0

    rms = librosa.feature.rms(y=y_trim, frame_length=512, hop_length=256)[0]
    rms_thresh = max(float(np.percentile(rms, 35)), 1e-4)
    active_mask = rms >= rms_thresh

    f0_full = librosa.yin(y=y_trim, fmin=300, fmax=4000, sr=sr, frame_length=1024, hop_length=256)
    min_len = min(len(f0_full), len(active_mask))
    f0_active = f0_full[:min_len][active_mask[:min_len]]
    f0_valid = f0_active[np.isfinite(f0_active) & (f0_active >= 300.0) & (f0_active <= 4000.0)]
    if f0_valid.size == 0:
        f0_valid = np.array([0.0], dtype=np.float32)

    f0_slope = float(np.polyfit(np.arange(len(f0_valid)), f0_valid, 1)[0]) if len(f0_valid) > 1 else 0.0
    f0_voiced_ratio = float(np.mean(active_mask)) if active_mask.size > 0 else 0.0

    onset_env = librosa.onset.onset_strength(y=y_trim, sr=sr, hop_length=256)
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=256)
    tempo = float(librosa.feature.tempo(onset_envelope=onset_env, sr=sr)[0])

    centroid = librosa.feature.spectral_centroid(y=y_trim, sr=sr, hop_length=256)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_trim, sr=sr, hop_length=256)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y_trim, sr=sr, hop_length=256)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y_trim, frame_length=512, hop_length=256)[0]
    mfcc = librosa.feature.mfcc(y=y_trim, sr=sr, n_mfcc=13, hop_length=256)

    feats = {
        "raw_duration_sec": raw_dur,
        "trim_duration_sec": trim_dur,
        "trim_ratio": float(trim_dur / raw_dur) if raw_dur > 0 else 0.0,
        "f0_min": float(np.min(f0_valid)),
        "f0_max": float(np.max(f0_valid)),
        "f0_mean": float(np.mean(f0_valid)),
        "f0_var": float(np.var(f0_valid)),
        "f0_slope": f0_slope,
        "f0_voiced_ratio": f0_voiced_ratio,
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "onset_count": float(len(onset_frames)),
        "onset_rate": float(len(onset_frames) / max(trim_dur, 1e-3)),
        "onset_strength_mean": float(np.mean(onset_env)) if onset_env.size > 0 else 0.0,
        "tempo_bpm": tempo,
        "centroid_mean": float(np.mean(centroid)),
        "centroid_std": float(np.std(centroid)),
        "bandwidth_mean": float(np.mean(bandwidth)),
        "rolloff_mean": float(np.mean(rolloff)),
        "zcr_mean": float(np.mean(zcr)),
    }
    for i in range(mfcc.shape[0]):
        feats[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        feats[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))
    return feats

def main():
    parser = argparse.ArgumentParser(description="Keyboard-gated live SCM-DL whistle demo")
    parser.add_argument("--duration", type=float, default=1.5, help="Recording window in seconds")
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate")
    parser.add_argument("--cooldown", type=float, default=1.2, help="Cooldown between triggers in seconds")
    parser.add_argument("--conf-thresh", type=float, default=0.35, help="Minimum softmax confidence")
    parser.add_argument("--execute", action="store_true", help="Actually execute mapped command (default: dry-run)")
    args = parser.parse_args()

    ckpt_dir = Path("checkpoints")
    feat_meta = json.loads((ckpt_dir / "selected_features_k20.json").read_text(encoding="utf-8"))
    sel_cols = feat_meta["features"]
    scaler = joblib.load(ckpt_dir / "scaler_sel_k20.joblib")
    le = joblib.load(ckpt_dir / "label_encoder.joblib")

    model = SCMDL(in_dim=len(sel_cols), num_classes=len(le.classes_))
    state = torch.load(ckpt_dir / "scmdl_best_sel_k20.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    mode_str = "EXECUTE" if args.execute else "DRY-RUN"
    print(f"Hazir [{mode_str}] | cooldown={args.cooldown}s | conf_thresh={args.conf_thresh}")
    print("Islik kaydi icin [ENTER] tusuna bas, cikmak icin 'q' yazip [ENTER] tusuna bas.")

    last_trigger = 0.0
    while True:
        key = input("\n> ").strip().lower()
        if key == "q":
            break

        now = time.monotonic()
        if now - last_trigger < args.cooldown:
            remain = args.cooldown - (now - last_trigger)
            print(f"[COOLDOWN] Bekle: {remain:.2f}s kaldi.")
            continue

        print(f"Dinleniyor ({args.duration:.1f}s)...")
        audio = sd.rec(int(args.duration * args.sr), samplerate=args.sr, channels=1, dtype="float32")
        sd.wait()
        y = audio.reshape(-1)

        all_feats = extract_all_features(y, sr=args.sr)
        x = np.array([float(all_feats.get(c, 0.0)) for c in sel_cols], dtype=np.float32).reshape(1, -1)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x_scaled = scaler.transform(x)

        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(x_scaled).float()), dim=-1).numpy()[0]

        pred_idx = int(np.argmax(probs))
        pred_label = str(le.inverse_transform([pred_idx])[0])
        conf = float(probs[pred_idx])
        last_trigger = time.monotonic()

        print(f"Tahmin: {pred_label} (guven={conf:.3f})")
        if conf < args.conf_thresh:
            print("[SKIP] Guven esiginin altinda.")
            continue

        cmd = COMMAND_MAP.get(pred_label, f"echo '{pred_label}'")
        if args.execute:
            print(f"[EXEC] {cmd}")
            subprocess.run(["powershell", "-NoProfile", "-Command", cmd], check=False)
        else:
            print(f"[DRY-RUN] {cmd}")

if __name__ == "__main__":
    main()
