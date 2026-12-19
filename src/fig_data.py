"""Figures that only need the dataset: workflow, sample images, class distribution."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
d = np.load("../results/dataset.npz"); X, y, C = d["X"], d["y"], list(d["classes"])
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"

# Fig 2: one example per class
rng = np.random.default_rng(3)
fig, ax = plt.subplots(2, 6, figsize=(9, 4.2))
for k, a in enumerate(ax.flat):
    i = rng.choice(np.where(y == k)[0]); a.imshow(X[i], cmap="inferno"); a.set_title(C[k], fontsize=9); a.axis("off")
plt.tight_layout(); plt.savefig("../figures/fig2_samples.png", dpi=200, bbox_inches="tight"); plt.close()

# Fig 3: class distribution (horizontal bars, sorted)
cnt = np.bincount(y); o = np.argsort(cnt)
fig, a = plt.subplots(figsize=(7, 4))
cols = [GREY if C[k] == "No-Anomaly" else BLUE for k in o]
a.barh([C[k] for k in o], cnt[o], color=cols, height=0.65)
for j, k in enumerate(o): a.text(cnt[k] + 80, j, f"{cnt[k]:,}", va="center", fontsize=9, color=INK)
a.set_xlabel("Number of images"); a.set_xlim(0, 11500); a.grid(axis="x", color="#e6e6e6"); a.set_axisbelow(True)
a.set_title("Class distribution of InfraredSolarModules (20,000 images)", fontsize=11, loc="left")
plt.tight_layout(); plt.savefig("../figures/fig3_distribution.png", dpi=200, bbox_inches="tight"); plt.close()

# Fig 1: workflow
steps = ["IR images\n20,000 images\n40×24 px", "Preprocess\nnormalise,\nsplit 70/15/15", "Augment\nflips and\nshifts", "Train models\nbalanced loss,\nCodeCarbon",
         "Evaluate\naccuracy,\nmacro-F1", "Green metrics\nenergy, CO₂,\nsize, latency", "INT8\nquantization\nfor edge"]
fig, a = plt.subplots(figsize=(12, 1.9)); a.set_xlim(0, len(steps) * 1.7); a.set_ylim(0, 1); a.axis("off")
for i, s in enumerate(steps):
    x = i * 1.7 + 0.1
    a.add_patch(FancyBboxPatch((x, 0.12), 1.35, 0.76, boxstyle="round,pad=0.02,rounding_size=0.08",
                               fc="#eaf2fc" if i not in (5, 6) else "#fdeee6", ec=BLUE if i not in (5, 6) else ORANGE, lw=1.4))
    a.text(x + 0.675, 0.5, s, ha="center", va="center", fontsize=8.3, color=INK)
    if i < len(steps) - 1: a.annotate("", xy=(x + 1.62, 0.5), xytext=(x + 1.37, 0.5), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.3))
plt.savefig("../figures/fig1_workflow.png", dpi=200, bbox_inches="tight"); plt.close()
print("done")
