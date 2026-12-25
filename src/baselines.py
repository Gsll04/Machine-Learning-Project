import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import chi2, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES_PATH = Path("data/processed/features.csv")
SPLIT_MIXED_PATH = Path("data/processed/split_mixed.csv")
SPLIT_UNSEEN_PATH = Path("data/processed/split_unseen.csv")
REPORT_DIR = Path("reports")
META_COLS = {"file_path", "participant_id", "command_norm", "folder_class"}

SEED = 42
K_VALUES = [10, 20, 35, 50]  # Full feature set ('none') is evaluated separately once per model
SGKF_FOLDS = 5
SGKF_CONFIGS = [("none", None), ("anova", 50), ("mi", 50)]


def normalize_participant_id(pid: str) -> str:
    """Collapse hyphen/underscore variants like '230316066-C06-R1' to '230316066'."""
    return re.split(r"[_-]+", str(pid).strip())[0]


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


def make_classifier(model_name: str):
    if model_name == "RFC":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    if model_name == "ETC":
        return ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    if model_name == "SVC":
        return SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED)
    if model_name == "DTC":
        return DecisionTreeClassifier(random_state=SEED)
    raise ValueError(f"Unsupported model: {model_name}")


def prepare_train_test_views(X_train_raw: np.ndarray, y_train: np.ndarray, X_test_raw: np.ndarray):
    """Fit imputer, scalers, and univariate rankings strictly on training data (computed once per split)."""
    imp = SimpleImputer(strategy="median")
    X_tr_imp = imp.fit_transform(X_train_raw)
    X_te_imp = imp.transform(X_test_raw)

    std = StandardScaler()
    X_tr_std = std.fit_transform(X_tr_imp)
    X_te_std = std.transform(X_te_imp)

    # Chi-square requires non-negative values (some features like pitch slope can be negative)
    mm = MinMaxScaler(clip=True)
    X_tr_mm = mm.fit_transform(X_tr_imp)
    X_te_mm = mm.transform(X_te_imp)

    rankings = {
        "chi2": np.nan_to_num(chi2(X_tr_mm, y_train)[0], nan=0.0),
        "anova": np.nan_to_num(f_classif(X_tr_std, y_train)[0], nan=0.0),
        "mi": np.nan_to_num(mutual_info_classif(X_tr_std, y_train, random_state=SEED), nan=0.0),
    }
    return X_tr_std, X_te_std, X_tr_mm, X_te_mm, rankings


def slice_selected_features(
    sel_name: str, k_eff: int,
    X_tr_std: np.ndarray, X_te_std: np.ndarray,
    X_tr_mm: np.ndarray, X_te_mm: np.ndarray,
    rankings: dict[str, np.ndarray],
):
    if sel_name == "none":
        return X_tr_std, X_te_std
    keep_idx = np.sort(np.argsort(rankings[sel_name])[::-1][:k_eff])
    if sel_name == "chi2":
        # Re-standardize selected [0, 1] features using train-only stats so SVC stays well-conditioned
        sc = StandardScaler()
        return sc.fit_transform(X_tr_mm[:, keep_idx]), sc.transform(X_te_mm[:, keep_idx])
    return X_tr_std[:, keep_idx], X_te_std[:, keep_idx]


def run_split_experiment(
    feat_df: pd.DataFrame, feature_cols: list[str], split_path: Path, split_col: str, exp_name: str
) -> pd.DataFrame:
    split_df = pd.read_csv(split_path)[["file_path", split_col]]
    df = feat_df.merge(split_df, on="file_path", how="inner")
    if exp_name == "Unseen_User":
        audit_unseen_leakage(df, split_col)

    train_df = df[df[split_col] == "train"]
    test_df = df[df[split_col] == "test"]
    X_train_raw = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df["command_norm"].astype(str).to_numpy()
    X_test_raw = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df["command_norm"].astype(str).to_numpy()
    classes = sorted(df["command_norm"].astype(str).unique())

    X_tr_std, X_te_std, X_tr_mm, X_te_mm, rankings = prepare_train_test_views(
        X_train_raw, y_train, X_test_raw
    )
    grid = [("none", len(feature_cols))] + [
        (sel_name, min(k_val, len(feature_cols)))
        for sel_name in ("chi2", "anova", "mi")
        for k_val in K_VALUES
    ]

    results = []
    best_score = -1.0
    best_meta = None
    best_preds = None

    for sel_name, k_eff in grid:
        X_tr, X_te = slice_selected_features(
            sel_name, k_eff, X_tr_std, X_te_std, X_tr_mm, X_te_mm, rankings
        )
        for model_name in ("RFC", "ETC", "SVC", "DTC"):
            clf = make_classifier(model_name)
            clf.fit(X_tr, y_train)
            preds = clf.predict(X_te)
            row = {
                "experiment": exp_name,
                "selector": sel_name,
                "k": k_eff,
                "model": model_name,
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision_macro": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
                "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
                "weighted_f1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
            }
            results.append(row)
            if row["macro_f1"] > best_score:
                best_score = row["macro_f1"]
                best_meta = row
                best_preds = preds

    out_df = pd.DataFrame(results).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    out_path = REPORT_DIR / f"baselines_{exp_name.lower()}.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")

    # Export confusion matrix and per-class metrics for the best baseline per split
    tag = f"{exp_name.lower()}_{best_meta['model'].lower()}_{best_meta['selector']}_k{best_meta['k']}"
    cm_df = pd.DataFrame(confusion_matrix(y_test, best_preds, labels=classes), index=classes, columns=classes)
    cm_df.to_csv(REPORT_DIR / f"baselines_cm_{tag}.csv", encoding="utf-8")
    cls_report = classification_report(
        y_test, best_preds, labels=classes, target_names=classes, output_dict=True, zero_division=0
    )
    pd.DataFrame(cls_report).T.round(4).to_csv(REPORT_DIR / f"baselines_class_report_{tag}.csv", encoding="utf-8")

    print(f"\n=== {exp_name} (Top 8 by Macro-F1; saved best CM -> {tag}) ===")
    print(out_df.head(8)[["selector", "k", "model", "accuracy", "precision_macro", "recall_macro", "macro_f1"]].to_string(index=False))
    return out_df


def run_group_cv(feat_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Run 5-fold StratifiedGroupKFold across normalized participants to reduce single-split variance."""
    X = feat_df[feature_cols].to_numpy(dtype=np.float64)
    y = feat_df["command_norm"].astype(str).to_numpy()
    groups = feat_df["participant_id"].astype(str).map(normalize_participant_id).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=SGKF_FOLDS)
    folds = list(sgkf.split(X, y, groups=groups))
    fold_views = []
    for fold_idx, (tr_idx, te_idx) in enumerate(folds, 1):
        overlap = set(groups[tr_idx]) & set(groups[te_idx])
        if overlap:
            raise RuntimeError(f"Group leakage detected in fold {fold_idx}: {overlap}")
        views = prepare_train_test_views(X[tr_idx], y[tr_idx], X[te_idx])
        fold_views.append((tr_idx, te_idx, views))

    rows = []
    print(f"\n=== {SGKF_FOLDS}-Fold StratifiedGroupKFold (Unseen Users, {len(set(groups))} normalized IDs) ===")
    for sel_name, k_val in SGKF_CONFIGS:
        k_eff = len(feature_cols) if k_val is None else min(k_val, len(feature_cols))
        for model_name in ("RFC", "ETC", "SVC", "DTC"):
            f1_list, acc_list = [], []
            for tr_idx, te_idx, views in fold_views:
                X_tr, X_te = slice_selected_features(sel_name, k_eff, *views)
                clf = make_classifier(model_name)
                clf.fit(X_tr, y[tr_idx])
                preds = clf.predict(X_te)
                f1_list.append(float(f1_score(y[te_idx], preds, average="macro", zero_division=0)))
                acc_list.append(float(accuracy_score(y[te_idx], preds)))
            row = {
                "selector": sel_name,
                "k": k_eff,
                "model": model_name,
                "accuracy_mean": round(float(np.mean(acc_list)), 4),
                "accuracy_std": round(float(np.std(acc_list)), 4),
                "macro_f1_mean": round(float(np.mean(f1_list)), 4),
                "macro_f1_std": round(float(np.std(f1_list)), 4),
                "fold_macro_f1": ";".join(f"{v:.4f}" for v in f1_list),
            }
            rows.append(row)
            print(
                f"  {sel_name:5s} k={k_eff:3d} | {model_name:3s} "
                f"| Macro-F1={row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f} "
                f"| Acc={row['accuracy_mean']:.4f} +/- {row['accuracy_std']:.4f}"
            )

    cv_df = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    cv_df.to_csv(REPORT_DIR / "baselines_sgkf5_unseen.csv", index=False, encoding="utf-8")
    return cv_df


def main() -> None:
    for required in (FEATURES_PATH, SPLIT_MIXED_PATH, SPLIT_UNSEEN_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Missing required input file: {required}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    feat_df = pd.read_csv(FEATURES_PATH)
    feature_cols = [c for c in feat_df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(feat_df[c])]
    print(f"Loaded {len(feat_df)} rows, {len(feature_cols)} numeric features.")

    run_split_experiment(feat_df, feature_cols, SPLIT_MIXED_PATH, "split_mixed", "Mixed_User")
    run_split_experiment(feat_df, feature_cols, SPLIT_UNSEEN_PATH, "split_unseen", "Unseen_User")
    run_group_cv(feat_df, feature_cols)
    print(f"\nSaved baseline reports under {REPORT_DIR}/")


if __name__ == "__main__":
    main()
