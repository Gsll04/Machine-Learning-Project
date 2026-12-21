import pandas as pd
import numpy as np
from pathlib import Path

p = Path("data/processed/features.csv")
df = pd.read_csv(p)
meta = {"file_path", "participant_id", "command_norm", "folder_class", "label", "speaker_id", "split", "group"}
num_cols = [c for c in df.columns if c not in meta and pd.api.types.is_numeric_dtype(df[c])]

for c in num_cols:
    s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    med = s.median()
    df[c] = s.fillna(0.0 if pd.isna(med) else med)

df.to_csv(p, index=False, encoding="utf-8")
nan_inf = int(df[num_cols].isna().sum().sum() + np.isinf(df[num_cols].to_numpy()).sum())
print(f"Temizlendi | satir={len(df)} | ozellik_sayisi={len(num_cols)} | nan_inf={nan_inf}")
