from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

feat_path = Path("data/processed/features.csv")
if not feat_path.exists():
    raise FileNotFoundError("data/processed/features.csv bulunamadi.")

df = pd.read_csv(feat_path)
out_dir = Path("reports")
out_dir.mkdir(parents=True, exist_ok=True)

label_col = "command_norm" if "command_norm" in df.columns else "folder_class"
user_col = "participant_id" if "participant_id" in df.columns else None
ignore_cols = {
    label_col, "command_norm", "folder_class", "file_path", "file",
    "filepath", "path", "participant_id", "participant", "user_id", "split", "group"
}
feature_cols = [c for c in df.columns if c not in ignore_cols and pd.api.types.is_numeric_dtype(df[c])]

def load_split_masks(mode: str):
    candidates = (
        [Path("data/processed/split_mixed.csv"), Path("data/splits/mixed_user.csv"), Path("data/splits/splits_mixed_user.csv")]
        if mode == "mixed"
        else [Path("data/processed/split_unseen.csv"), Path("data/splits/unseen_user.csv"), Path("data/splits/splits_unseen_user.csv")]
    )
    for cp in candidates:
        if cp.exists():
            sdf = pd.read_csv(cp)
            if "split" in sdf.columns and "file_path" in sdf.columns and "file_path" in df.columns:
                m = df[["file_path"]].merge(sdf[["file_path", "split"]], on="file_path", how="left")
                tr = (m["split"] == "train").to_numpy()
                te = (m["split"] == "test").to_numpy()
                if tr.sum() > 0 and te.sum() > 0:
                    return tr, te

    if mode == "unseen" and user_col:
        users = df[user_col].dropna().astype(str).unique()
        rng = np.random.default_rng(42)
        held_out = set(rng.choice(users, size=max(1, len(users) // 4), replace=False))
        te = df[user_col].astype(str).isin(held_out).to_numpy()
        tr = ~te
        return tr, te

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(sss.split(df, df[label_col]))
    tr = np.zeros(len(df), dtype=bool)
    te = np.zeros(len(df), dtype=bool)
    tr[tr_idx] = True
    te[te_idx] = True
    return tr, te

results = []
selected_counts = {col: 0 for col in feature_cols}
k = min(20, len(feature_cols))

for mode in ["mixed", "unseen"]:
    tr_mask, te_mask = load_split_masks(mode)
    X_tr_raw = df.loc[tr_mask, feature_cols].to_numpy(dtype=float)
    X_te_raw = df.loc[te_mask, feature_cols].to_numpy(dtype=float)
    y_tr = df.loc[tr_mask, label_col].astype(str).to_numpy()
    y_te = df.loc[te_mask, label_col].astype(str).to_numpy()

    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(imp.fit_transform(X_tr_raw))
    X_te = scaler.transform(imp.transform(X_te_raw))

    # 1) Lasso / L1 (OneVsRest + saga, sinif basi |coef_| ortalamasiyla top-k)
    try:
        base_lr = LogisticRegression(l1_ratio=1.0, solver="saga", C=0.5, max_iter=1500, random_state=42)
    except TypeError:
        base_lr = LogisticRegression(penalty="l1", solver="saga", C=0.5, max_iter=1500, random_state=42)

    ovr = OneVsRestClassifier(base_lr)
    ovr.fit(X_tr, y_tr)
    coef_mat = np.vstack([np.abs(est.coef_).ravel() for est in ovr.estimators_])
    scores = coef_mat.mean(axis=0)
    top_idx = np.argsort(scores)[::-1][:k]
    mask_l = np.zeros(len(feature_cols), dtype=bool)
    mask_l[top_idx] = True

    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_tr[:, mask_l], y_tr)
    pred = clf.predict(X_te[:, mask_l])
    results.append({
        "split": mode,
        "method": "Lasso_L1_OVR_RF",
        "n_features": int(mask_l.sum()),
        "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
    })
    for col, m in zip(feature_cols, mask_l):
        if m:
            selected_counts[col] += 1

    # 2) RFE aileleri
    rfe_estimators = {
        "RFE_RFC": RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1),
        "RFE_ETC": ExtraTreesClassifier(n_estimators=120, random_state=42, n_jobs=-1),
        "RFE_SVC_linear": LinearSVC(random_state=42, max_iter=2000),
        "RFE_DTC": DecisionTreeClassifier(random_state=42),
    }
    for name, est in rfe_estimators.items():
        rfe = RFE(estimator=est, n_features_to_select=k, step=max(1, len(feature_cols) // 10))
        X_tr_r = rfe.fit_transform(X_tr, y_tr)
        X_te_r = rfe.transform(X_te)
        eval_clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
        eval_clf.fit(X_tr_r, y_tr)
        pred = eval_clf.predict(X_te_r)
        results.append({
            "split": mode,
            "method": name,
            "n_features": int(X_tr_r.shape[1]),
            "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
        })
        for col, m in zip(feature_cols, rfe.support_):
            if m:
                selected_counts[col] += 1

res_df = pd.DataFrame(results)
res_df.to_csv(out_dir / "feature_selection_ablation.csv", index=False)

top_feats = sorted(selected_counts.items(), key=lambda x: x[1], reverse=True)[:15]
lines = [
    "# Oznitelik Secimi Ablasyonu (Lasso + RFE)",
    "",
    "Not: Boruta paketi ortamda varsayilan degilse bu kosuda atlanir; imputer/scaler/secici yalnizca train setinde fit edilmistir.",
    "",
    "## En Sik Secilen 15 Oznitelik",
]
for col, cnt in top_feats:
    lines.append(f"- `{col}`: {cnt} kosuda secildi")

(out_dir / "feature_selection_summary.md").write_text("\n".join(lines), encoding="utf-8")
print(res_df.to_string(index=False))
print("\nOzeti kaydedildi: reports/feature_selection_ablation.csv ve reports/feature_selection_summary.md")

