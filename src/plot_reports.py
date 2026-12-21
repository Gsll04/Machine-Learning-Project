from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Path("reports/figs").mkdir(parents=True, exist_ok=True)

for tag, title in [("mixed_user", "SCM-DL Mixed-User"), ("unseen_user", "SCM-DL Unseen-User")]:
    cm_path = Path(f"reports/cm_scmdl_{tag}.csv")
    if not cm_path.exists():
        continue
    df = pd.read_csv(cm_path, index_col=0)
    mat = df.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(np.arange(len(df.columns)))
    ax.set_yticks(np.arange(len(df.index)))
    ax.set_xticklabels(df.columns, rotation=45, ha="right")
    ax.set_yticklabels(df.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if mat[i, j] > mat.max() * 0.55 else "black"
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", color=color, fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"reports/figs/cm_{tag}.png", dpi=200)
    plt.close()

# Model karşılaştırma grafiği
models = ["ETC (base)", "SCM-DL", "RFC (base)", "SCM-DL"]
splits = ["Mixed", "Mixed", "Unseen", "Unseen"]
f1_vals = [0.5370, 0.5281, 0.2150, 0.2310]
colors = ["#2563eb", "#0ea5e9", "#d97706", "#f59e0b"]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar([f"{s}\n{m}" for s, m in zip(splits, models)], f1_vals, color=colors)
ax.set_ylim(0, 0.68)
ax.set_ylabel("Macro F1")
ax.set_title("Baseline vs. SCM-DL Karşılaştırması")
for b, v in zip(bars, f1_vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig("reports/figs/model_comparison.png", dpi=200)
plt.close()
print("Grafikler reports/figs altina kaydedildi.")
