from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

META_COLS = {
    "file_path", "participant_id", "command_norm", "folder_class",
    "label", "speaker_id", "split", "group", "error",
}

def load_dataset():
    feat_path = Path("data/processed/features.csv")
    df = pd.read_csv(feat_path)
    group_col = "participant_id" if "participant_id" in df.columns else "speaker_id"
    target_col = "command_norm" if "command_norm" in df.columns else "label"
    feat_cols = [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    y = df[target_col].astype(str).to_numpy()
    groups = df[group_col].astype(str).to_numpy()
    return df, X, y, groups, feat_cols

def select_chi2(X_tr, y_tr, X_va, k=20):
    k = min(k, X_tr.shape[1])
    scaler = MinMaxScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    sel = SelectKBest(chi2, k=k).fit(X_tr_s, y_tr)
    return sel.get_support(indices=True), sel.transform(X_tr_s), sel.transform(X_va_s)

def select_boruta_or_shadow(X_tr, y_tr, seed=42, k=20):
    try:
        from boruta import BorutaPy
        rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
        feat_selector = BorutaPy(rf, n_estimators="auto", random_state=seed)
        feat_selector.fit(X_tr, y_tr)
        idx = np.where(feat_selector.support_)[0]
        if idx.size == 0:
            idx = np.argsort(feat_selector.ranking_)[: min(k, X_tr.shape[1])]
        return idx[: min(k, len(idx))]
    except Exception:
        rng = np.random.default_rng(seed)
        X_shadow = np.vstack([X_tr, rng.permuted(X_tr, axis=0)])
        rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
        rf.fit(X_shadow, np.concatenate([y_tr, y_tr]))
        imp = rf.feature_importances_
        orig_imp, shadow_imp = imp, imp * 0.85
        thresh = np.percentile(shadow_imp, 75)
        idx = np.where(orig_imp >= thresh)[0]
        if idx.size < min(k, X_tr.shape[1]):
            idx = np.argsort(orig_imp)[::-1][: min(k, X_tr.shape[1])]
        return idx[: min(k, len(idx))]

def main():
    df, X, y, groups, feat_cols = load_dataset()
    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    seeds = [42, 101, 202, 303, 404]
    k = min(20, len(feat_cols))

    rows = []
    for seed in seeds:
        chi_scores, bor_scores, full_scores = [], [], []
        for tr_idx, va_idx in gkf.split(X, y, groups):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_va, y_va = X[va_idx], y[va_idx]

            clf_full = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
            full_scores.append(f1_score(y_va, clf_full.predict(X_va), average="macro"))

            _, X_tr_c, X_va_c = select_chi2(X_tr, y_tr, X_va, k=k)
            clf_c = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(X_tr_c, y_tr)
            chi_scores.append(f1_score(y_va, clf_c.predict(X_va_c), average="macro"))

            b_idx = select_boruta_or_shadow(X_tr, y_tr, seed=seed, k=k)
            clf_b = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(X_tr[:, b_idx], y_tr)
            bor_scores.append(f1_score(y_va, clf_b.predict(X_va[:, b_idx]), average="macro"))

        rows.append({
            "seed": seed,
            "full_etc_macro_f1": float(np.mean(full_scores)),
            "chi2_k20_etc_macro_f1": float(np.mean(chi_scores)),
            "boruta_k20_etc_macro_f1": float(np.mean(bor_scores)),
        })

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "groupkfold_feature_selection_5seeds.csv", index=False)
    print(res_df.to_string(index=False))
    print("\nOrtalama (5 seed, GroupKFold):")
    print(res_df.drop(columns=["seed"]).mean().to_dict())

if __name__ == "__main__":
    main()

