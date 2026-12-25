from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT_DIR = Path("reports")
FIG_DIR = REPORT_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(cm_path: Path, out_path: Path, title: str, cmap: str = "Blues") -> None:
    df = pd.read_csv(cm_path, index_col=0)
    mat = df.to_numpy()
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    im = ax.imshow(mat, cmap=cmap)
    ax.set_xticks(np.arange(len(df.columns)))
    ax.set_yticks(np.arange(len(df.index)))
    ax.set_xticklabels(df.columns, rotation=45, ha="right")
    ax.set_yticklabels(df.index)
    thresh = mat.max() * 0.55 if mat.size else 0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if mat[i, j] > thresh else "black"
            ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", color=color, fontsize=8.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def build_model_comparison() -> None:
    scmdl_path = REPORT_DIR / "scmdl_results.csv"
    bl_mixed_path = REPORT_DIR / "baselines_mixed_user.csv"
    bl_unseen_path = REPORT_DIR / "baselines_unseen_user.csv"
    if not (scmdl_path.exists() and bl_mixed_path.exists() and bl_unseen_path.exists()):
        print("[SKIP] Missing scmdl_results.csv or baselines_*.csv for model_comparison.png.")
        return

    scmdl_df = pd.read_csv(scmdl_path)
    bl_m = pd.read_csv(bl_mixed_path).sort_values("macro_f1", ascending=False).iloc[0]
    bl_u = pd.read_csv(bl_unseen_path).sort_values("macro_f1", ascending=False).iloc[0]
    sc_m = scmdl_df[scmdl_df["experiment"] == "Mixed_User"].sort_values("macro_f1", ascending=False).iloc[0]
    sc_u = scmdl_df[scmdl_df["experiment"] == "Unseen_User"].sort_values("macro_f1", ascending=False).iloc[0]

    labels = [
        f"Mixed\n{bl_m['model']}\n({bl_m['selector']}, k={int(bl_m['k'])})",
        f"Mixed\nSCM-DL\n({sc_m['selector']}, k={int(sc_m['k'])})",
        f"Unseen\n{bl_u['model']}\n({bl_u['selector']}, k={int(bl_u['k'])})",
        f"Unseen\nSCM-DL\n({sc_u['selector']}, k={int(sc_u['k'])})",
    ]
    vals = [float(bl_m["macro_f1"]), float(sc_m["macro_f1"]), float(bl_u["macro_f1"]), float(sc_u["macro_f1"])]
    bar_colors = ["#2563eb", "#0ea5e9", "#d97706", "#f59e0b"]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    bars = ax.bar(labels, vals, color=bar_colors, width=0.62)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("Best Baseline vs. Best SCM-DL (Macro F1)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=300)
    plt.close(fig)


def build_sgkf_plot() -> None:
    cv_path = REPORT_DIR / "baselines_sgkf5_unseen.csv"
    if not cv_path.exists():
        print("[SKIP] baselines_sgkf5_unseen.csv not found; skipping sgkf5_unseen.png.")
        return
    cv_df = pd.read_csv(cv_path)
    best_per_model = (
        cv_df.sort_values("macro_f1_mean", ascending=False)
        .groupby("model", as_index=False)
        .first()
        .sort_values("macro_f1_mean", ascending=False)
    )
    labels = [
        f"{r['model']}\n({r['selector']}, k={int(r['k'])})"
        for _, r in best_per_model.iterrows()
    ]
    means = best_per_model["macro_f1_mean"].to_numpy(dtype=float)
    stds = best_per_model["macro_f1_std"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color="#0f766e", alpha=0.9, width=0.55)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro F1 (Mean +/- Std)")
    ax.set_title("5-Fold StratifiedGroupKFold (Unseen Users)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.02, f"{m:.3f}", ha="center", fontsize=8.8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sgkf5_unseen.png", dpi=300)
    plt.close(fig)


def main() -> None:
    for split_tag, title_prefix in (("mixed_user", "SCM-DL Mixed-User"), ("unseen_user", "SCM-DL Unseen-User")):
        matches = sorted(REPORT_DIR.glob(f"scmdl_cm_{split_tag}_*.csv"))
        if not matches:
            print(f"[SKIP] No scmdl_cm_{split_tag}_*.csv found in {REPORT_DIR}/")
            continue
        cm_path = matches[-1]
        cfg_label = cm_path.stem.replace(f"scmdl_cm_{split_tag}_", "").replace("_", " ")
        plot_confusion_matrix(cm_path, FIG_DIR / f"cm_{split_tag}.png", f"{title_prefix} ({cfg_label})")
        print(f"Saved cm_{split_tag}.png from {cm_path.name}")

    bl_u_cms = sorted(REPORT_DIR.glob("baselines_cm_unseen_user_*.csv"))
    if bl_u_cms:
        cm_path = bl_u_cms[-1]
        cfg_label = cm_path.stem.replace("baselines_cm_unseen_user_", "").replace("_", " ")
        plot_confusion_matrix(
            cm_path, FIG_DIR / "cm_baseline_unseen.png", f"Best Baseline Unseen-User ({cfg_label})", cmap="Oranges"
        )
        print(f"Saved cm_baseline_unseen.png from {cm_path.name}")

    build_model_comparison()
    build_sgkf_plot()
    print(f"All available charts saved under {FIG_DIR}/")


if __name__ == "__main__":
    main()
