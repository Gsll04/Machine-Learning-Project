import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

META_COLS = {
    "file_path", "participant_id", "command_norm", "folder_class",
    "label", "speaker_id", "split", "group", "error",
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

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def select_top_features_shadow(X_tr, y_tr, seed=42, k=20):
    rng = np.random.default_rng(seed)
    n_feat = X_tr.shape[1]
    X_shadow = np.vstack([X_tr, rng.permuted(X_tr, axis=0)])
    y_shadow = np.concatenate([y_tr, y_tr])
    rf = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    rf.fit(X_shadow, y_shadow)
    imp = rf.feature_importances_
    return np.argsort(imp)[::-1][: min(k, n_feat)]

def train_scmdl_fold(X_tr, y_tr, X_va, y_va, num_classes, seed=42, epochs=25, batch_size=64, lr=1e-3):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SCMDL(X_tr.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).long())
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_va).float().to(device))
        preds = logits.argmax(dim=-1).cpu().numpy()
    return model, preds

def main():
    df = pd.read_csv("data/processed/features.csv")
    group_col = "participant_id" if "participant_id" in df.columns else "speaker_id"
    target_col = "command_norm" if "command_norm" in df.columns else "label"
    feat_cols = [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]

    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str).to_numpy())
    groups = df[group_col].astype(str).to_numpy()

    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    seeds = [42, 101, 202]
    k = min(20, len(feat_cols))

    ckpt_dir = Path("checkpoints")
    rep_dir = Path("reports")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    best_model, best_scaler, best_cols, best_f1 = None, None, None, -1.0
    all_preds, all_trues = [], []

    for seed in seeds:
        fold_f1_full, fold_f1_sel = [], []
        for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_va, y_va = X[va_idx], y[va_idx]

            # Full features + StandardScaler
            sc_full = StandardScaler().fit(X_tr)
            m_full, p_full = train_scmdl_fold(
                sc_full.transform(X_tr), y_tr, sc_full.transform(X_va), y_va, len(le.classes_), seed=seed
            )
            fold_f1_full.append(f1_score(y_va, p_full, average="macro"))

            # Selected k=20 features (leak-free inside fold)
            sel_idx = select_top_features_shadow(X_tr, y_tr, seed=seed, k=k)
            sc_sel = StandardScaler().fit(X_tr[:, sel_idx])
            m_sel, p_sel = train_scmdl_fold(
                sc_sel.transform(X_tr[:, sel_idx]), y_tr, sc_sel.transform(X_va[:, sel_idx]), y_va, len(le.classes_), seed=seed
            )
            f1_sel = f1_score(y_va, p_sel, average="macro")
            fold_f1_sel.append(f1_sel)

            if seed == 42:
                all_preds.extend(p_sel.tolist())
                all_trues.extend(y_va.tolist())
            if f1_sel > best_f1:
                best_f1 = f1_sel
                best_model = m_sel
                best_scaler = sc_sel
                best_cols = [feat_cols[i] for i in sel_idx]

        rows.append({
            "seed": seed,
            "scmdl_full_macro_f1": float(np.mean(fold_f1_full)),
            "scmdl_sel_k20_macro_f1": float(np.mean(fold_f1_sel)),
        })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(rep_dir / "scmdl_selected_5seeds.csv", index=False)

    # Save best artifacts for realtime inference
    torch.save(best_model.state_dict(), ckpt_dir / "scmdl_best_sel_k20.pt")
    joblib.dump(best_scaler, ckpt_dir / "scaler_sel_k20.joblib")
    joblib.dump(le, ckpt_dir / "label_encoder.joblib")
    (ckpt_dir / "selected_features_k20.json").write_text(
        json.dumps({"features": best_cols, "best_groupkfold_macro_f1": best_f1}, indent=2),
        encoding="utf-8",
    )

    # Metrics & CM summary (seed=42 OOF)
    cm = confusion_matrix(all_trues, all_preds)
    np.savetxt(rep_dir / "cm_scmdl_sel_k20_seed42.csv", cm, delimiter=",", fmt="%d")
    metrics_summary = {
        "macro_precision": float(precision_score(all_trues, all_preds, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(all_trues, all_preds, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(all_trues, all_preds, average="macro", zero_division=0)),
        "5seed_full_mean": float(res_df["scmdl_full_macro_f1"].mean()),
        "5seed_sel_k20_mean": float(res_df["scmdl_sel_k20_macro_f1"].mean()),
    }
    (rep_dir / "scmdl_metrics_summary.json").write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")

    print(res_df.to_string(index=False))
    print("\nSummary:", json.dumps(metrics_summary, indent=2))

if __name__ == "__main__":
    main()

