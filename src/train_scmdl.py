import json
import random
import re
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

FEATURES_PATH = Path("data/processed/features.csv")
SPLIT_MIXED_PATH = Path("data/processed/split_mixed.csv")
SPLIT_UNSEEN_PATH = Path("data/processed/split_unseen.csv")
REPORT_DIR = Path("reports")
CHECKPOINT_DIR = Path("checkpoints")
META_COLS = {"file_path", "participant_id", "command_norm", "folder_class"}

SEED = 42
EPOCHS = 60
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
BRANCH_OUT_DIMS = {"temporal": 64, "spectral": 64, "mfcc": 128}
EXPERIMENTS = [
    ("none", None),
    ("anova", 20),
    ("anova", 35),
    ("anova", 50),
    ("mi", 50),
]
CHECKPOINT_CFG = ("anova", 50)  # Default configuration saved for live demo


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_participant_id(pid: str) -> str:
    return re.split(r"[_-]+", str(pid).strip())[0]


def map_feature_branches(cols: list[str]) -> dict[str, list[int]]:
    """Assign every feature to one acoustic domain branch; fails if any feature is unmapped."""
    branches = {
        "temporal": [i for i, c in enumerate(cols) if c.startswith((
            "active_", "span_", "burst_", "longest_pause", "energy_center",
            "duration", "rms_", "amp_", "crest_", "zcr_", "f0_", "voiced_",
        ))],
        "spectral": [i for i, c in enumerate(cols) if c.startswith((
            "spectral_", "centroid", "bandwidth", "rolloff", "flatness",
        ))],
        "mfcc": [i for i, c in enumerate(cols) if c.startswith("mfcc_")],
    }
    assigned = [i for idxs in branches.values() for i in idxs]
    if len(assigned) != len(cols) or len(set(assigned)) != len(cols):
        missing = [cols[i] for i in range(len(cols)) if i not in set(assigned)]
        raise ValueError(f"Unmapped or overlapping features ({len(missing)}): {missing[:10]}")
    # Skip empty branches so feature selection never creates a dead nn.Linear(0, d_out) layer
    return {name: idxs for name, idxs in branches.items() if len(idxs) > 0}


class SCMDL(nn.Module):
    """Split-Combine-Merge network with dynamic acoustic domain branches."""

    def __init__(self, branch_indices: dict[str, list[int]], num_classes: int = 10, dropout: float = DROPOUT):
        super().__init__()
        self.branch_names = list(branch_indices.keys())
        self.branch_indices = branch_indices

        self.split_branches = nn.ModuleDict()
        combine_in = 0
        for name in self.branch_names:
            d_out = BRANCH_OUT_DIMS.get(name, 64)
            self.split_branches[name] = nn.Sequential(
                nn.Linear(len(branch_indices[name]), d_out),
                nn.BatchNorm1d(d_out),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            combine_in += d_out

        self.pairs = list(combinations(self.branch_names, 2))
        if self.pairs:
            self.combine_layers = nn.ModuleDict({
                f"{a}_{b}": nn.Sequential(
                    nn.Linear(BRANCH_OUT_DIMS.get(a, 64) + BRANCH_OUT_DIMS.get(b, 64), 128),
                    nn.Sigmoid(),  
                )
                for a, b in self.pairs
            })
            merge_in = 128 * len(self.pairs)
        else:
            self.combine_layers = None
            merge_in = BRANCH_OUT_DIMS.get(self.branch_names[0], 64)

        self.merge_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = {name: self.split_branches[name](x[:, self.branch_indices[name]]) for name in self.branch_names}
        if self.combine_layers:
            pair_outs = [self.combine_layers[f"{a}_{b}"](torch.cat([outs[a], outs[b]], dim=1)) for a, b in self.pairs]
            merged = torch.cat(pair_outs, dim=1)
        else:
            merged = outs[self.branch_names[0]]
        return self.merge_head(merged)


def select_features(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
    feature_cols: list[str], selector_name: str, k: int | None,
):
    """Fit feature selector strictly on training data to prevent leakage."""
    if selector_name == "none" or k is None or k >= len(feature_cols):
        return X_train, X_test, list(feature_cols), np.arange(len(feature_cols))

    k_eff = min(k, len(feature_cols))
    if selector_name == "anova":
        selector = SelectKBest(score_func=f_classif, k=k_eff)
    elif selector_name == "mi":
        selector = SelectKBest(score_func=lambda X, y: mutual_info_classif(X, y, random_state=SEED), k=k_eff)
    else:
        raise ValueError(f"Unsupported selector: {selector_name}")

    X_tr_sel = selector.fit_transform(X_train, y_train)
    X_te_sel = selector.transform(X_test)
    keep_idx = selector.get_support(indices=True)
    selected_cols = [feature_cols[i] for i in keep_idx]
    return X_tr_sel, X_te_sel, selected_cols, keep_idx


def audit_unseen_leakage(df: pd.DataFrame, split_col: str) -> None:
    """Warn if normalized participant IDs appear in both train and test partitions."""
    pids = df["participant_id"].astype(str).map(normalize_participant_id)
    tr_ids = set(pids[df[split_col] == "train"])
    te_ids = set(pids[df[split_col] == "test"])
    overlap = sorted(tr_ids & te_ids)
    if overlap:
        print(f"[WARNING] Unseen split has real participant overlap after ID normalization: {overlap}")
        print("          Re-run patched audit_dataset.py + splits.py to eliminate this leakage.")
    else:
        print(f"[OK] Unseen split leakage check passed: {len(tr_ids)} train users, {len(te_ids)} test users, 0 overlap.")


def train_and_evaluate(
    feat_df: pd.DataFrame, feature_cols: list[str], split_path: Path, split_col: str,
    exp_name: str, selector_name: str, k: int | None, device: torch.device, save_artifacts: bool = False,
) -> dict:
    set_seed(SEED)
    split_df = pd.read_csv(split_path)[["file_path", split_col]]
    df = feat_df.merge(split_df, on="file_path", how="inner")

    if exp_name == "Unseen_User" and selector_name == "none":
        audit_unseen_leakage(df, split_col)

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(df["command_norm"].astype(str).to_numpy())
    tr_mask = (df[split_col] == "train").to_numpy()
    te_mask = (df[split_col] == "test").to_numpy()

    # Leak-free scaling fitted on training data only
    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(df.loc[tr_mask, feature_cols].to_numpy(dtype=np.float32))
    X_test_full = scaler.transform(df.loc[te_mask, feature_cols].to_numpy(dtype=np.float32))
    y_train, y_test = y_all[tr_mask], y_all[te_mask]

    X_train, X_test, selected_cols, keep_idx = select_features(
        X_train_full, y_train, X_test_full, feature_cols, selector_name, k
    )
    branch_indices = map_feature_branches(selected_cols)

    # Guard BatchNorm1d against a trailing batch of size 1
    drop_last = len(X_train) % BATCH_SIZE == 1
    loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=drop_last,
    )

    model = SCMDL(branch_indices, num_classes=len(encoder.classes_), dropout=DROPOUT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, dtype=torch.float32).to(device)).argmax(dim=1).cpu().numpy()

    metrics = {
        "experiment": exp_name,
        "model": "SCM-DL",
        "selector": selector_name,
        "k": len(selected_cols),
        "branches": ",".join(f"{name}:{len(idxs)}" for name, idxs in branch_indices.items()),
        "n_train": int(tr_mask.sum()),
        "n_test": int(te_mask.sum()),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision_macro": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
    }
    print(
        f"{exp_name:11s} | {selector_name:5s} k={len(selected_cols):3d} [{metrics['branches']:16s}] "
        f"| Acc={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f}"
    )

    if save_artifacts:
        tag = f"{exp_name.lower()}_{selector_name}_k{len(selected_cols)}"
        classes = list(encoder.classes_)
        cm_df = pd.DataFrame(confusion_matrix(y_test, preds), index=classes, columns=classes)
        cm_df.to_csv(REPORT_DIR / f"scmdl_cm_{tag}.csv", encoding="utf-8")

        cls_report = classification_report(y_test, preds, target_names=classes, output_dict=True, zero_division=0)
        pd.DataFrame(cls_report).T.round(4).to_csv(REPORT_DIR / f"scmdl_class_report_{tag}.csv", encoding="utf-8")

        # Save model weights + preprocessing stats for reproducible live inference
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CHECKPOINT_DIR / f"scmdl_{tag}.pt")
        config = {
            "experiment": exp_name,
            "selector": selector_name,
            "k": len(selected_cols),
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
            "classes": classes,
            "feature_cols_all": feature_cols,
            "selected_indices": [int(i) for i in keep_idx],
            "selected_features": selected_cols,
            "branch_indices": branch_indices,
            "branch_out_dims": {name: BRANCH_OUT_DIMS.get(name, 64) for name in branch_indices},
            "scaler_mean": [float(v) for v in scaler.mean_],
            "scaler_scale": [float(v) for v in scaler.scale_],
            "metrics": metrics,
        }
        (CHECKPOINT_DIR / f"scmdl_{tag}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    return metrics


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    feat_df = pd.read_csv(FEATURES_PATH)
    feature_cols = [c for c in feat_df.columns if c not in META_COLS]
    full_branches = map_feature_branches(feature_cols)
    print(f"Loaded {len(feat_df)} rows, {len(feature_cols)} features | device={device}")
    print(f"Full domain branches: { {name: len(idxs) for name, idxs in full_branches.items()} }")

    results = []
    for exp_name, split_path, split_col in (
        ("Mixed_User", SPLIT_MIXED_PATH, "split_mixed"),
        ("Unseen_User", SPLIT_UNSEEN_PATH, "split_unseen"),
    ):
        for selector_name, k in EXPERIMENTS:
            save_ckpt = (selector_name, k) == CHECKPOINT_CFG
            results.append(
                train_and_evaluate(
                    feat_df, feature_cols, split_path, split_col,
                    exp_name, selector_name, k, device, save_artifacts=save_ckpt,
                )
            )

    out_path = REPORT_DIR / "scmdl_results.csv"
    pd.DataFrame(results).to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved results to {out_path} and demo checkpoints to {CHECKPOINT_DIR}/")


if __name__ == "__main__":
    main()
