import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

manifest_path = Path("data/processed/manifest.csv")
df = pd.read_csv(manifest_path)

# Sadece sağlam dosyaları al (M4A-as-WAV 10 dosya raporda notlanıp hariç tutulur)
clean_df = df[df["status"] == "ok"].copy()

def parse_command(row):
    cmd = str(row["command_id"]).strip().upper()
    if re.fullmatch(r"C\d{1,2}", cmd):
        return f"C{int(cmd[1:]):02d}"
    m = re.search(r"[-_](C\d{1,2})[-_]", Path(row["file_path"]).stem.upper())
    if m:
        return f"C{int(m.group(1)[1:]):02d}"
    return f"C{int(row['folder_class']):02d}"

clean_df["command_norm"] = clean_df.apply(parse_command, axis=1)
clean_df["participant_id"] = clean_df["participant_id"].astype(str).str.strip()

clean_df.to_csv("data/processed/manifest_clean.csv", index=False, encoding="utf-8")

# Experiment A: Mixed-User (%80 train / %20 test)
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(sss.split(clean_df, clean_df["command_norm"]))
mixed_df = clean_df.copy()
mixed_df["split_mixed"] = "train"
mixed_df.iloc[test_idx, mixed_df.columns.get_loc("split_mixed")] = "test"
mixed_df.to_csv("data/processed/split_mixed.csv", index=False, encoding="utf-8")

# Experiment B: Unseen-User (kişi bazlı %80 / %20, sıfır sızıntı)
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
tr_g, te_g = next(gss.split(clean_df, clean_df["command_norm"], groups=clean_df["participant_id"]))
unseen_df = clean_df.copy()
unseen_df["split_unseen"] = "train"
unseen_df.iloc[te_g, unseen_df.columns.get_loc("split_unseen")] = "test"
unseen_df.to_csv("data/processed/split_unseen.csv", index=False, encoding="utf-8")

overlap = set(unseen_df[unseen_df["split_unseen"] == "train"]["participant_id"]) & set(
    unseen_df[unseen_df["split_unseen"] == "test"]["participant_id"]
)

print("Temiz kayit:", len(clean_df))
print("Sinif dagilimi:\n", clean_df["command_norm"].value_counts().sort_index())
print("Mixed train/test:", mixed_df["split_mixed"].value_counts().to_dict())
print("Unseen train/test:", unseen_df["split_unseen"].value_counts().to_dict())
print("Unseen kisi kesisimi (0 olmali):", len(overlap))
