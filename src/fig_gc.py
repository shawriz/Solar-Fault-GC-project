"""Figures + tables for the two green computing paths and the preliminary experiment."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
PATHS = {"Heavy path: ResNet-18": "stage0_resnet18", "Lite path: SimpleCNN": "stage0_simplecnn"}
G = {p: json.load(open(f"../results/gc_{t}.json")) for p, t in PATHS.items() if os.path.exists(f"../results/gc_{t}.json")}
P = {k: json.load(open(f"../results/runs/{k}.json")) for k in ["hog_svm", "rf_pixels", "simplecnn", "solarlitenet", "solarlitenet_noattn"]}
E = json.load(open("../results/efficiency.json")) if os.path.exists("../results/efficiency.json") else {}
d = np.load("../results/dataset.npz"); C = list(d["classes"]); yt = d["y"][d["test"]]; TH = 85.9
STAGE_COL = {"Stage 0": "#257de0", "GC-1": "#f9b98f", "GC-2": "#f47230", "GC-3": "#b8470f"}
RED, INK = "#ec4647", "#191919"

def final_stage(g):
    S = list(g); last = "Stage 0"
    for s in S[1:]:
        if not g[s]["passes"]: return last, s
        last = s
    return last, None

# Fig 4: before/after, one row per path
fig, ax = plt.subplots(len(G), 4, figsize=(14, 3.3 * len(G)), squeeze=False)
for r, (pname, g) in enumerate(G.items()):
    S = list(g)
    panels = [("Test accuracy (%)", [g[s]["acc"] * 100 for s in S], "{:.2f}"),
              ("Model size, gzip (MB)", [g[s]["size_gzip_mb"] for s in S], "{:.2f}"),
              ("Inference energy (J / 1,000 images)", [g[s]["joule_per_1k"] for s in S], "{:.1f}"),
              ("CPU latency, 1 image (ms)", [g[s]["latency_ms"] for s in S], "{:.2f}")]
    for c, (t, v, f) in enumerate(panels):
        a = ax[r, c]; b = a.bar(S, v, color=[STAGE_COL[s] for s in S], width=0.62)
        for bar, val in zip(b, v): a.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f.format(val), ha="center", va="bottom", fontsize=8.3, color=INK)
        a.set_title(t if r == 0 else "", fontsize=9.5, loc="left"); a.grid(axis="y", color="#e6e6e6"); a.set_axisbelow(True); a.tick_params(axis="x", labelsize=8.5)
        if c == 0:
            a.set_ylabel(pname, fontsize=9.5, fontweight="bold")
            a.axhline(TH, ls="--", color=RED, lw=1.2); a.text(-0.4, TH + 0.35, "base paper 85.9%", color=RED, fontsize=7.8)
            a.set_ylim(min(v + [TH]) - 5, max(v + [TH]) + 2.5)
        else: a.set_ylim(0, max(v) * 1.18)
plt.tight_layout(); plt.savefig("../figures/fig4_before_after.png", dpi=200, bbox_inches="tight"); plt.close()

# Fig 5: validation accuracy curves of Stage 0
fig, a = plt.subplots(figsize=(7, 3.8))
for (pname, t), col in zip(PATHS.items(), ["#257de0", "#f47230"]):
    h = json.load(open(f"../results/runs/{t}.json"))["history"]
    a.plot([e["epoch"] for e in h], [e["val_acc"] * 100 for e in h], color=col, lw=2, label=pname.replace(" path:", ":"))
a.axhline(TH, ls="--", color=RED, lw=1.2); a.text(1, TH + 0.5, "base paper 85.9%", color=RED, fontsize=8.5)
a.set_xlabel("Epoch"); a.set_ylabel("Validation accuracy (%)"); a.grid(color="#e6e6e6"); a.set_axisbelow(True); a.legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig("../figures/fig5_curves.png", dpi=200, bbox_inches="tight"); plt.close()

# Fig 6 + 7 on the heavy path
g = G["Heavy path: ResNet-18"]; fin, stop = final_stage(g); print("heavy final:", fin, "stopped at:", stop)
o = np.argsort(g[fin]["per_class_f1"])
fig, a = plt.subplots(figsize=(7.5, 4.8)); hgt = 0.38
cmp = ["Stage 0", "GC-3"]   # before vs after all three GC steps
for j, s in enumerate(cmp):
    a.barh(np.arange(12) + (j - 0.5) * hgt, np.array(g[s]["per_class_f1"])[o] * 100, height=hgt - 0.04, color=STAGE_COL[s], label=s + (" (no GC)" if s == "Stage 0" else ""))
a.set_yticks(range(12)); a.set_yticklabels([C[i] for i in o]); a.set_xlabel("Test F1 (%)"); a.set_xlim(0, 100)
a.grid(axis="x", color="#e6e6e6"); a.set_axisbelow(True); a.legend(frameon=False, loc="lower right", fontsize=9)
plt.tight_layout(); plt.savefig("../figures/fig6_perclass.png", dpi=200, bbox_inches="tight"); plt.close()
pr = np.array(g[cmp[1]]["pred"]); cm = np.zeros((12, 12)); np.add.at(cm, (yt, pr), 1); cmn = cm / cm.sum(1, keepdims=True)
fig, a = plt.subplots(figsize=(7.2, 6.2)); im = a.imshow(cmn * 100, cmap="Blues", vmin=0, vmax=100)
for i in range(12):
    for j in range(12):
        if cm[i, j] > 0: a.text(j, i, f"{cmn[i,j]*100:.0f}", ha="center", va="center", fontsize=7.5, color="white" if cmn[i, j] > 0.55 else INK)
a.set_xticks(range(12)); a.set_xticklabels(C, rotation=60, ha="right", fontsize=8.5); a.set_yticks(range(12)); a.set_yticklabels(C, fontsize=8.5)
a.set_xlabel("Predicted class"); a.set_ylabel("True class"); a.spines[:].set_visible(False)
cb = plt.colorbar(im, fraction=0.04); cb.set_label("Share of the true class (%)")
plt.tight_layout(); plt.savefig("../figures/fig7_confusion.png", dpi=200, bbox_inches="tight"); plt.close()

# Tables (markdown) for writing
L = []
for pname, g in G.items():
    fin, stop = final_stage(g); L += [f"## {pname}  final={fin} stop={stop}", "| Stage | Acc | MacroF1 | BinAcc | BinF1 | params | nonzero | size MB | gz MB | lat ms | img/s | J/1k | train Wh | CO2 g | min | after-prune acc | pass |"]
    for s in g:
        x = g[s]; L.append(f"| {s} | {x['acc']*100:.2f} | {x['macro_f1']*100:.2f} | {x['bin_acc']*100:.2f} | {x['bin_f1']*100:.2f} | {x['params']} | {x['nonzero_params']} | {x['size_mb']:.3f} | {x['size_gzip_mb']:.3f} | {x['latency_ms']:.2f} | {x['throughput']:.0f} | {x['joule_per_1k']:.2f} | {x['train_energy_kwh']*1000:.2f} | {x['train_co2_kg']*1000:.2f} | {x.get('train_time_s',0)/60:.1f} | {x.get('acc_right_after_prune','-')} | {x['passes']} |")
    L += ["per-class F1", "| class | " + " | ".join(g) + " |"]
    for i, c in enumerate(C): L.append(f"| {c} | " + " | ".join(f"{g[s]['per_class_f1'][i]*100:.1f}" for s in g) + " |")
L += ["", "## PRELIM", "| Model | Acc | MacroF1 | BinAcc | train Wh | CO2 g | min | params | MACs M | J/1k | lat ms |"]
for k, r in P.items():
    e = E.get(k, {}); L.append(f"| {k} | {r['test_acc']*100:.2f} | {r['test_macro_f1']*100:.2f} | {r['bin_acc']*100:.2f} | {r['train_energy_kwh']*1000:.2f} | {r['train_co2_kg']*1000:.2f} | {r['train_time_s']/60:.1f} | {e.get('params','-')} | {e.get('macs_m','-')} | {e.get('joule_per_1k','-')} | {e.get('latency_ms','-')} |")
open("../results/gc_tables.md", "w").write("\n".join(L)); print("\n".join(L))
