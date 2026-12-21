from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

feat_df = pd.read_csv("data/processed/features.csv")
meta_cols = {"file_path", "participant_id", "command_norm", "folder_class"}
feature_cols = [c for c in feat_df.columns if c not in meta_cols]

idx_temporal = [i for i, c in enumerate(feature_cols) if c.startswith(("duration", "rms", "zcr", "f0_"))]
idx_spectral = [i for i, c in enumerate(feature_cols) if c.startswith(("centroid", "bandwidth", "rolloff", "flatness"))]
idx_mfcc = [i for i, c in enumerate(feature_cols) if c.startswith("mfcc_")]

class SCMDL(nn.Module):
    def __init__(self, d_temp, d_spec, d_mfcc, num_classes=10):
        super().__init__()
        self.net_temp = nn.Sequential(nn.Linear(d_temp, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3))
        self.net_spec = nn.Sequential(nn.Linear(d_spec, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3))
        self.net_mfcc = nn.Sequential(nn.Linear(d_mfcc, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3))
        self.combine = nn.Sequential(nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3))
        self.merge_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        h1 = self.net_temp(x[:, idx_temporal])
        h2 = self.net_spec(x[:, idx_spectral])
        h3 = self.net_mfcc(x[:, idx_mfcc])
        return self.merge_head(self.combine(torch.cat([h1, h2, h3], dim=1)))

def run_report(split_file, split_col, exp_name, epochs=60):
    split_df = pd.read_csv(split_file)[["file_path", split_col]]
    df = feat_df.merge(split_df, on="file_path", how="inner")
    le = LabelEncoder()
    y_all = le.fit_transform(df["command_norm"].to_numpy())
    tr = (df[split_col] == "train").to_numpy()
    te = (df[split_col] == "test").to_numpy()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df.loc[tr, feature_cols].to_numpy(dtype=np.float32))
    X_test = scaler.transform(df.loc[te, feature_cols].to_numpy(dtype=np.float32))
    y_train, y_test = y_all[tr], y_all[te]

    loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=64, shuffle=True
    )
    model = SCMDL(len(idx_temporal), len(idx_spectral), len(idx_mfcc), len(le.classes_)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32).to(device)).argmax(dim=1).cpu().numpy()

    cm = confusion_matrix(y_test, preds)
    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv(f"reports/cm_scmdl_{exp_name.lower()}.csv")
    Path(f"reports/cls_scmdl_{exp_name.lower()}.txt").write_text(
        classification_report(y_test, preds, target_names=le.classes_, digits=4), encoding="utf-8"
    )
    print(f"\n=== {exp_name} Confusion Matrix ===")
    print(pd.DataFrame(cm, index=le.classes_, columns=le.classes_))

run_report("data/processed/split_mixed.csv", "split_mixed", "Mixed_User")
run_report("data/processed/split_unseen.csv", "split_unseen", "Unseen_User")
