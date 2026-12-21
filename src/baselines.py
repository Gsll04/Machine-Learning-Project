from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

feat_df = pd.read_csv("data/processed/features.csv")
meta_cols = {"file_path", "participant_id", "command_norm", "folder_class"}
feature_cols = [c for c in feat_df.columns if c not in meta_cols]

selectors = {
    "anova": f_classif,
    "mi": lambda X, y: mutual_info_classif(X, y, random_state=42),
}

models = {
    "RFC": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "ETC": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "SVC": SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42),
    "DTC": DecisionTreeClassifier(random_state=42),
}

k_values = [10, 20, min(35, len(feature_cols)), len(feature_cols)]

def run_experiment(split_file, split_col, exp_name):
    split_df = pd.read_csv(split_file)[["file_path", split_col]]
    df = feat_df.merge(split_df, on="file_path", how="inner")

    train_df = df[df[split_col] == "train"]
    test_df = df[df[split_col] == "test"]

    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df["command_norm"].to_numpy()
    X_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df["command_norm"].to_numpy()

    results = []
    for sel_name, score_func in selectors.items():
        for k in k_values:
            k_eff = min(k, X_train.shape[1])
            for model_name, base_clf in models.items():
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("selector", SelectKBest(score_func=score_func, k=k_eff)),
                    ("clf", base_clf),
                ])
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
                results.append({
                    "experiment": exp_name,
                    "selector": sel_name,
                    "k": k_eff,
                    "model": model_name,
                    "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                    "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
                })

    out_df = pd.DataFrame(results)
    out_path = Path(f"reports/baselines_{exp_name.lower()}.csv")
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\n=== {exp_name} (En iyi 8) ===")
    print(out_df.sort_values("macro_f1", ascending=False).head(8).to_string(index=False))

run_experiment("data/processed/split_mixed.csv", "split_mixed", "Mixed_User")
run_experiment("data/processed/split_unseen.csv", "split_unseen", "Unseen_User")
