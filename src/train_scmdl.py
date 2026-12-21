import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

feat_df = pd.read_csv("data/processed/features.csv")
meta_cols = {"file_path", "participant_id", "command_norm", "folder_class"}
feature_cols = [c for c in feat_df.columns if c not in meta_cols]

# Split: zaman/enerji/pitch (Split-1), spektral (Split-2), MFCC (Split-3)
idx_temporal = [i for i, c in enumerate(feature_cols) if c.startswith(("duration", "rms", "zcr", "f0_"))]
idx_spectral = [i for i, c in enumerate(feature_cols) if c.startswith(("centroid", "bandwidth", "rolloff", "flatness"))]
idx_mfcc = [i for i, c in enumerate(feature_cols) if c.startswith("mfcc_")]

class SCMDL(nn.Module):
    def __init__(self, d_temp, d_spec, d_mfcc, num_classes=10):
        super().__init__()
        # Split branches
        self.net_temp = nn.Sequential(nn.Linear(d_temp, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3))
        self.net_spec = nn.Sequential(nn.Linear(d_spec, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3))
        self.net_mfcc = nn.Sequential(nn.Linear(d_mfcc, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3))

        # Combine
        comb_dim = 64 + 64 + 128
        self.combine = nn.Sequential(nn.Linear(comb_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3))

        # Merge + 10-class head
        self.merge_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, x):
        h1 = self.net_temp(x[:, idx_temporal])
        h2 = self.net_spec(x[:, idx_spectral])
        h3 = self.net_mfcc(x[:, idx_mfcc])
        comb = self.combine(torch.cat([h1, h2, h3], dim=1))
        return self.merge_head(comb)

def eval_split(split_file, split_col, exp_name, epochs=60, batch_size=64, lr=1e-3):
    split_df = pd.read_csv(split_file)[["file_path", split_col]]
    df = feat_df.merge(split_df, on="file_path", how="inner")

    le = LabelEncoder()
    y_all = le.fit_transform(df["command_norm"].to_numpy())

    tr_mask = (df[split_col] == "train").to_numpy()
    te_mask = (df[split_col] == "test").to_numpy()

    X_train = df.loc[tr_mask, feature_cols].to_numpy(dtype=np.float32)
    X_test = df.loc[te_mask, feature_cols].to_numpy(dtype=np.float32)
    y_train = y_all[tr_mask]
    y_test = y_all[te_mask]

    # Sızıntısız ölçekleme: yalnızca train ile fit
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = SCMDL(len(idx_temporal), len(idx_spectral), len(idx_mfcc), num_classes=len(le.classes_)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32).to(device)).argmax(dim=1).cpu().numpy()

    acc = accuracy_score(y_test, preds)
    mf1 = f1_score(y_test, preds, average="macro")
    print(f"{exp_name} (SCM-DL) -> accuracy: {acc:.4f}, macro_f1: {mf1:.4f}")
    return {"experiment": exp_name, "model": "SCM-DL", "accuracy": round(float(acc), 4), "macro_f1": round(float(mf1), 4)}

res = [
    eval_split("data/processed/split_mixed.csv", "split_mixed", "Mixed_User"),
    eval_split("data/processed/split_unseen.csv", "split_unseen", "Unseen_User"),
]
Path("reports").mkdir(exist_ok=True)
pd.DataFrame(res).to_csv("reports/scmdl_results.csv", index=False, encoding="utf-8")
