import re
from pathlib import Path
import pandas as pd
import soundfile as sf

raw_dir = Path("data/raw")
rows = []

for wav_path in sorted(raw_dir.rglob("*.wav")):
    parts = [p for p in re.split(r"[_-]+", wav_path.stem.strip()) if p]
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

manifest_df = pd.DataFrame(rows)
out_path = Path("data/processed/manifest.csv")
manifest_df.to_csv(out_path, index=False, encoding="utf-8")

print(f"Total files: {len(manifest_df)}")
print("Status distribution:\n", manifest_df["status"].value_counts(dropna=False))
print("Folder distribution:\n", manifest_df["folder_class"].value_counts(dropna=False))
print("Command distribution:\n", manifest_df["command_id"].value_counts(dropna=False))
print("Unique participants:", manifest_df["participant_id"].nunique())
