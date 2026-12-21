from pathlib import Path
import pandas as pd
import soundfile as sf

raw_dir = Path("data/raw")
rows = []

for wav_path in sorted(raw_dir.rglob("*.wav")):
    parts = wav_path.stem.split("_")
    participant_id = parts[0] if len(parts) >= 1 else "UNKNOWN"
    command_id = parts[1] if len(parts) >= 2 else "UNKNOWN"
    repetition_id = parts[2] if len(parts) >= 3 else "UNKNOWN"
    folder_class = wav_path.parent.name

    try:
        info = sf.info(str(wav_path))
        duration = info.frames / info.samplerate if info.samplerate else 0.0
        status = "ok"
        error = ""
    except Exception as exc:
        duration = 0.0
        status = "corrupt"
        error = str(exc)

    rows.append({
        "file_path": str(wav_path),
        "folder_class": folder_class,
        "participant_id": participant_id,
        "command_id": command_id,
        "repetition_id": repetition_id,
        "sample_rate": getattr(info, "samplerate", None) if status == "ok" else None,
        "channels": getattr(info, "channels", None) if status == "ok" else None,
        "duration_sec": round(duration, 4),
        "status": status,
        "error": error,
    })

df = pd.DataFrame(rows)
out_path = Path("data/processed/manifest.csv")
df.to_csv(out_path, index=False, encoding="utf-8")

print(f"Toplam dosya: {len(df)}")
print("Durum dagilimi:\n", df["status"].value_counts(dropna=False))
print("Klasor dagilimi:\n", df["folder_class"].value_counts(dropna=False))
print("Komut dagilimi:\n", df["command_id"].value_counts(dropna=False))
print("Katilimci sayisi:", df["participant_id"].nunique())
