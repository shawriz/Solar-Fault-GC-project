"""Fig. 1: the green computing workflow with the accuracy threshold check."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
BLUE, ORANGE, GREEN, RED, INK, GREY = "#257de0", "#f47230", "#008a17", "#ec4647", "#191919", "#666666"
fig, a = plt.subplots(figsize=(14, 3.4)); a.set_xlim(0, 16.2); a.set_ylim(0, 3.4); a.axis("off")
Y, H = 2.0, 0.95; MID = Y + H / 2
def box(x0, x1, t, ec, fc, y=Y, h=H):
    a.add_patch(FancyBboxPatch((x0, y), x1 - x0, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=1.5))
    a.text((x0 + x1) / 2, y + h / 2, t, ha="center", va="center", fontsize=8.6, color=INK)
def diamond(cx, t):
    a.add_patch(Polygon([(cx - 0.55, MID), (cx, MID + 0.6), (cx + 0.55, MID), (cx, MID - 0.6)], fc="white", ec=INK, lw=1.2))
    a.text(cx, MID, t, ha="center", va="center", fontsize=7.8, color=INK)
def arrow(x1, x2, c=GREY, t=None, y1=MID, y2=MID):
    a.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, shrinkA=0, shrinkB=0))
    if t: a.text((x1 + x2) / 2, max(y1, y2) + 0.1 if y1 == y2 else (y1 + y2) / 2, t, ha="center" if y1 == y2 else "left", fontsize=8, color=c, fontweight="bold")
box(0.1, 1.5, "IR dataset\n20,000 images\n70/15/15 split", BLUE, "#eaf2fc"); arrow(1.5, 1.9)
box(1.9, 3.4, "Stage 0\nResNet-18\nwithout GC", BLUE, "#eaf2fc"); arrow(3.4, 3.75)
diamond(4.3, "compare\nto\n85.9%"); arrow(4.85, 5.25, t="next")
for x0, t, dc in [(5.25, "GC-1\nknowledge\ndistillation", 7.55), (8.5, "GC-2\n50% weight\npruning", 10.8), (11.75, "GC-3\nINT8\nquantization", 14.05)]:
    box(x0, x0 + 1.4, t, ORANGE, "#fdeee6"); arrow(x0 + 1.4, dc - 0.55)
    diamond(dc, "acc ≥\n85.9%?")
    a.annotate("", xy=(dc, 0.85), xytext=(dc, MID - 0.6), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4, shrinkA=0, shrinkB=0))
    a.text(dc + 0.08, 1.12, "no", fontsize=8, color=RED, fontweight="bold")
    arrow(dc + 0.55, dc + 0.95, c=GREEN, t="yes")
box(15.0, 16.1, "Final\ngreen\nmodel", GREEN, "#e5f4e4")
box(7.0, 14.6, "STOP: keep the last model that was above the threshold", RED, "#fbebeb", y=0.2, h=0.65)
a.text(0.1, 0.55, "Threshold = 85.9%, the 12-class\naccuracy of the base paper [10].\nAt most 3 green computing steps.", fontsize=8.5, color=GREY, va="center")
plt.savefig("../figures/fig1_workflow.png", dpi=200, bbox_inches="tight"); plt.close(); print("ok")
