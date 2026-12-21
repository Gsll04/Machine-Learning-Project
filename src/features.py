import re
from pathlib import Path
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

manifest_path = Path("data/processed/manifest_clean.csv")
out_path = Path("data/processed/features.csv")

def extract_features(file_path: str, target_sr: int = 16000) -> dict:
    y, sr = sf.read(file_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != target_sr:
        y = librosa.resample(y=y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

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
    df = pd.read_csv(manifest_path)
    rows = []
    for idx, row in df.iterrows():
        fp = str(row["file_path"])
        try:
            f = extract_features(fp)
            for col in df.columns:
                if col != "file_path":
                    f[col] = row[col]
            f["file_path"] = fp
            rows.append(f)
        except Exception as exc:
            print(f"[SKIP] {fp}: {exc}")

    feat_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(out_path, index=False, encoding="utf-8")
    feat_cols = [c for c in feat_df.columns if c not in {"file_path", "label", "speaker_id", "split", "group"}]
    print(f"Kaydedildi: {out_path} | satir={len(feat_df)} | ozellik_sayisi={len(feat_cols)}")

if __name__ == "__main__":
    main()
