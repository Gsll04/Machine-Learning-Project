import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import (
    RFE,
    chi2,
    f_classif,
    mutual_info_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:
    from boruta import BorutaPy
except ImportError:
    BorutaPy = None

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

FEATURES_PATH = Path("data/processed/features.csv")
SPLIT_MIXED_PATH = Path("data/processed/split_mixed.csv")
SPLIT_UNSEEN_PATH = Path("data/processed/split_unseen.csv")
REPORT_DIR = Path("reports")
META_COLS = {"file_path", "participant_id", "command_norm", "folder_class"}

SEED = 42
K_VALUES = [20, 50]  # Compact (k=20) and SCM-DL-matched (k=50)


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


def make_lasso_lr() -> LogisticRegression:
    """Return a true L1 LogisticRegression across scikit-learn <1.8 and >=1.8."""
    sk_ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit())
    if sk_ver >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, solver="saga", C=0.5, max_iter=1500, tol=1e-3, random_state=SEED)
    return LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=1500, tol=1e-3, random_state=SEED)


def evaluate_subset(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    """Evaluate a selected feature subset with a fixed Random Forest probe."""
    clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    clf.fit(X_tr[:, mask], y_tr)
    preds = clf.predict(X_te[:, mask])
    return {
        "accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "precision_macro": round(float(precision_score(y_te, preds, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_te, preds, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_te, preds, average="weighted", zero_division=0)), 4),
    }


def main() -> None:
    for required in (FEATURES_PATH, SPLIT_MIXED_PATH, SPLIT_UNSEEN_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Missing required input file: {required}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    feat_df = pd.read_csv(FEATURES_PATH)
    feature_cols = [c for c in feat_df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(feat_df[c])]
    print(f"Loaded {len(feat_df)} rows, {len(feature_cols)} numeric features.")
    if BorutaPy is None:
        print("[INFO] Optional package 'Boruta' is not installed; skipping Boruta (install via: pip install Boruta).")

    results: list[dict] = []
    selected_counts = {col: 0 for col in feature_cols}
    selection_records: dict[str, list[str]] = {col: [] for col in feature_cols}
    n_runs_counted = 0

    for exp_name, split_path, split_col in (
        ("Mixed_User", SPLIT_MIXED_PATH, "split_mixed"),
        ("Unseen_User", SPLIT_UNSEEN_PATH, "split_unseen"),
    ):
        split_df = pd.read_csv(split_path)[["file_path", split_col]]
        df = feat_df.merge(split_df, on="file_path", how="inner")
        if exp_name == "Unseen_User":
            audit_unseen_leakage(df, split_col)

        tr_mask = (df[split_col] == "train").to_numpy()
        te_mask = (df[split_col] == "test").to_numpy()
        X_tr_raw = df.loc[tr_mask, feature_cols].to_numpy(dtype=np.float64)
        X_te_raw = df.loc[te_mask, feature_cols].to_numpy(dtype=np.float64)
        y_tr = df.loc[tr_mask, "command_norm"].astype(str).to_numpy()
        y_te = df.loc[te_mask, "command_norm"].astype(str).to_numpy()

        # Leak-free preprocessing fitted strictly on training data
        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_tr_raw)
        X_te_imp = imp.transform(X_te_raw)

        scaler = StandardScaler()
        X_tr_std = scaler.fit_transform(X_tr_imp)
        X_te_std = scaler.transform(X_te_imp)

        # Chi-square requires non-negative values (some features like pitch slope can be negative)
        mm_scaler = MinMaxScaler(clip=True)
        X_tr_mm = mm_scaler.fit_transform(X_tr_imp)
        X_te_mm = mm_scaler.transform(X_te_imp)

        chi2_scores = np.nan_to_num(chi2(X_tr_mm, y_tr)[0], nan=0.0)
        anova_scores = np.nan_to_num(f_classif(X_tr_std, y_tr)[0], nan=0.0)
        mi_scores = np.nan_to_num(mutual_info_classif(X_tr_std, y_tr, random_state=SEED), nan=0.0)

        ovr_lasso = OneVsRestClassifier(make_lasso_lr())
        ovr_lasso.fit(X_tr_std, y_tr)
        lasso_scores = np.vstack([np.abs(est.coef_).ravel() for est in ovr_lasso.estimators_]).mean(axis=0)

        score_rankings = {
            "Chi2": chi2_scores,
            "ANOVA": anova_scores,
            "MI": mi_scores,
            "Lasso_L1_OVR": lasso_scores,
        }

        def record_result(method: str, k_val: int, mask: np.ndarray, eval_X_tr: np.ndarray, eval_X_te: np.ndarray) -> None:
            nonlocal n_runs_counted
            metrics = evaluate_subset(eval_X_tr, y_tr, eval_X_te, y_te, mask)
            results.append({
                "experiment": exp_name,
                "method": method,
                "k": int(mask.sum()),
                "n_train": int(tr_mask.sum()),
                "n_test": int(te_mask.sum()),
                **metrics,
            })
            print(
                f"{exp_name:11s} | {method:14s} | k={int(mask.sum()):3d} "
                f"| Acc={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f}"
            )
            tag = f"{exp_name[:1]}{k_val}:{method}"
            n_runs_counted += 1
            for col, keep in zip(feature_cols, mask):
                if keep:
                    selected_counts[col] += 1
                    selection_records[col].append(tag)

        # 1) SelectKBest (Chi2, ANOVA, MI) and L1 Lasso across K_VALUES
        for k_target in K_VALUES:
            k_eff = min(k_target, len(feature_cols))
            for name, scores in score_rankings.items():
                mask = np.zeros(len(feature_cols), dtype=bool)
                mask[np.argsort(scores)[::-1][:k_eff]] = True
                if name == "Chi2":
                    record_result(name, k_eff, mask, X_tr_mm, X_te_mm)
                else:
                    record_result(name, k_eff, mask, X_tr_std, X_te_std)

        # 2) RFE families across K_VALUES
        rfe_estimators = {
            "RFE_RFC": RandomForestClassifier(n_estimators=120, random_state=SEED, n_jobs=-1),
            "RFE_ETC": ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=-1),
            "RFE_SVC_linear": LinearSVC(random_state=SEED, max_iter=3000, dual="auto"),
            "RFE_DTC": DecisionTreeClassifier(random_state=SEED),
        }
        step = max(1, len(feature_cols) // 10)
        for name, est in rfe_estimators.items():
            for k_target in K_VALUES:
                k_eff = min(k_target, len(feature_cols))
                rfe = RFE(estimator=est, n_features_to_select=k_eff, step=step)
                rfe.fit(X_tr_std, y_tr)
                record_result(name, k_eff, rfe.support_, X_tr_std, X_te_std)

        # 3) Optional Boruta (wrapper/importance family)
        if BorutaPy is not None:
            rf_boruta = RandomForestClassifier(n_estimators=200, max_depth=7, random_state=SEED, n_jobs=-1)
            boruta = BorutaPy(rf_boruta, n_estimators="auto", verbose=0, random_state=SEED)
            boruta.fit(X_tr_imp, y_tr)
            mask_b = boruta.support_.astype(bool)
            if mask_b.any():
                record_result("Boruta", int(mask_b.sum()), mask_b, X_tr_std, X_te_std)
            else:
                print(f"[INFO] Boruta confirmed 0 features on {exp_name}; skipping evaluation row.")

    res_df = pd.DataFrame(results)
    csv_out = REPORT_DIR / "feature_selection_ablation.csv"
    res_df.to_csv(csv_out, index=False, encoding="utf-8")

    freq_df = (
        pd.DataFrame({
            "feature": feature_cols,
            "selected_count": [selected_counts[c] for c in feature_cols],
            "selection_rate": [round(selected_counts[c] / max(n_runs_counted, 1), 4) for c in feature_cols],
            "runs": [";".join(selection_records[c]) for c in feature_cols],
        })
        .sort_values(["selected_count", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    freq_out = REPORT_DIR / "feature_selection_frequencies.csv"
    freq_df.to_csv(freq_out, index=False, encoding="utf-8")

    boruta_note = (
        "Boruta was executed on training data only."
        if BorutaPy is not None
        else "Boruta package was not installed in this environment (install with `pip install Boruta` to include it)."
    )
    lines = [
        "# Feature Selection Ablation Summary",
        "",
        f"- Dataset features evaluated: `{len(feature_cols)}`",
        f"- Comparable selector runs counted: `{n_runs_counted}` (`K_VALUES={K_VALUES}`, probe: `RFC n_estimators=200`)",
        "- Leakage guard: imputer, `StandardScaler`, `MinMaxScaler(clip=True)` (for `Chi2`), and all selectors fitted strictly on training partitions.",
        f"- {boruta_note}",
        "",
        "## Best Results per Experiment (Macro-F1)",
        "",
        "| Experiment | Method | k | Accuracy | Macro-F1 | Weighted-F1 |",
        "| --- | --- | :---: | :---: | :---: | :---: |",
    ]
    for exp_name in ("Mixed_User", "Unseen_User"):
        top_rows = res_df[res_df["experiment"] == exp_name].sort_values("macro_f1", ascending=False).head(5)
        for _, r in top_rows.iterrows():
            lines.append(
                f"| {r['experiment']} | `{r['method']}` | {int(r['k'])} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} |"
            )

    lines += ["", "## Top 20 Most Consistently Selected Features", ""]
    for idx, r in freq_df.head(20).iterrows():
        lines.append(
            f"{idx + 1}. `{r['feature']}` — selected in **{int(r['selected_count'])}/{n_runs_counted}** runs ({r['selection_rate'] * 100:.1f}%)"
        )

    md_out = REPORT_DIR / "feature_selection_summary.md"
    md_out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved: {csv_out}, {freq_out}, and {md_out}")


if __name__ == "__main__":
    main()
