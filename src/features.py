from pathlib import Path
import librosa
import numpy as np
import pandas as pd

manifest_path = Path("data/processed/manifest_clean.csv")
df = pd.read_csv(manifest_path)

TARGET_SR = 16000
N_MFCC = 13

rows = []
errors = []

for idx, row in df.iterrows():
    path = row["file_path"]
    try:
        y, sr = librosa.load(path, sr=TARGET_SR, mono=True)
        if y.size == 0:
            raise ValueError("Bos ses sinyali")

        # Temel zaman-alanı öznitelikleri
        duration = len(y) / sr
        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]

        # Spektral öznitelikler
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        flatness = librosa.feature.spectral_flatness(y=y)[0]

        # Baskın / temel frekans tahmini (ıslık aralığına odaklı)
        f0 = librosa.yin(y=y, fmin=300, fmax=4000, sr=sr)
        f0_valid = f0[np.isfinite(f0) & (f0 > 0)]
        if f0_valid.size == 0:
            f0_valid = np.array([0.0])
        f0_slope = float(np.polyfit(np.arange(len(f0_valid)), f0_valid, 1)[0]) if len(f0_valid) > 1 else 0.0

        # MFCC özetleri
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)

        feat = {
            "file_path": path,
            "participant_id": str(row["participant_id"]),
            "command_norm": row["command_norm"],
            "folder_class": row["folder_class"],
            "duration_sec": float(duration),
            "rms_mean": float(np.mean(rms)),
            "rms_std": float(np.std(rms)),
            "rms_max": float(np.max(rms)),
            "zcr_mean": float(np.mean(zcr)),
            "zcr_std": float(np.std(zcr)),
            "centroid_mean": float(np.mean(centroid)),
            "centroid_std": float(np.std(centroid)),
            "bandwidth_mean": float(np.mean(bandwidth)),
            "bandwidth_std": float(np.std(bandwidth)),
            "rolloff_mean": float(np.mean(rolloff)),
            "flatness_mean": float(np.mean(flatness)),
            "f0_min": float(np.min(f0_valid)),
            "f0_max": float(np.max(f0_valid)),
            "f0_mean": float(np.mean(f0_valid)),
            "f0_var": float(np.var(f0_valid)),
            "f0_slope": f0_slope,
        }

        for i in range(N_MFCC):
            feat[f"mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
            feat[f"mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

        rows.append(feat)
    except Exception as exc:
        errors.append((path, str(exc)))

feat_df = pd.DataFrame(rows)
feat_df.to_csv("data/processed/features.csv", index=False, encoding="utf-8")

print("Cikarilan satir:", len(feat_df))
print("Sutun sayisi:", feat_df.shape[1])
print("Hata sayisi:", len(errors))
print("NaN/inf sayisi:", int(feat_df.select_dtypes(include=[np.number]).isin([np.inf, -np.inf]).sum().sum() + feat_df.isna().sum().sum()))
