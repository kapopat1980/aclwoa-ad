"""Schematic figures (pipeline, ACL-WOA flowchart), the CEC ablation chart and the graphical abstract.
Schematics contain no data; the ablation chart and the graphical abstract read from tables/."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd

BLUE, ORANGE, GRAY, DARK, LIGHT = "#257de0", "#f47230", "#9a9a9a", "#191919", "#eef4fc"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "savefig.dpi": 300})
FIG, TAB = Path(sys.argv[1]), Path(sys.argv[2])


def box(ax, x, y, w, h, text, fc="white", ec=DARK, bold=False, fs=7.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, text=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=0.8))
    if text:
        ax.text((x0 + x1) / 2 + 0.01, (y0 + y1) / 2, text, fontsize=6.3, color="#555555", va="center")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1 pipeline (snake layout)
fig, ax = plt.subplots(figsize=(7.2, 3.9)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
xs = [0.125, 0.375, 0.625, 0.875]; W, H = 0.225, 0.17
rows = [(0.80, ["OASIS-1 T88 volumes\n198 subjects\n(CDR 0 / 0.5 / 1 / 2)", "16 axial slices\nper subject\n(medial temporal band)",
                "Subject-level\n5-fold CV × 3 repeats", "Outer-training subjects\nsplit into s1 (60 %)\nand s2 (40 %)"], LIGHT),
        (0.47, ["XGBoost on selected\nfeatures of s2\n(chosen by inner CV)", "ACL-WOA-RFS on s2\nfitness: subject-grouped\ninner k-NN",
                "Pooled embeddings\nof s2 and test subjects\n(2048+2048+768 = 4864)", "Fine-tune ResNet-50,\nResNet-101, ConvNeXt-T\non s1 only"], "white"),
        (0.14, ["Slice probabilities on\nheld-out test subjects", "Subject-level\naggregation\n(mean probability)",
                "Metrics, Wilcoxon–Holm,\nFriedman–Nemenyi", "Grad-CAM and\nselected-feature maps"], "white")]
for k, (y, texts, fc) in enumerate(rows):
    for x, t in zip(xs, texts):
        box(ax, x, y, W, H, t, fc=fc, ec=BLUE if "ACL" in t else DARK, bold="ACL" in t, fs=6.4)
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if k == 1:
            arrow(ax, x1 - W / 2, y, x0 + W / 2, y)
        else:
            arrow(ax, x0 + W / 2, y, x1 - W / 2, y)
arrow(ax, xs[3], rows[0][0] - H / 2, xs[3], rows[1][0] + H / 2)
arrow(ax, xs[0], rows[1][0] - H / 2, xs[0], rows[2][0] + H / 2)
ax.text(0.5, 0.995, "Test subjects are never used for fine-tuning, normalisation, feature selection or model choice",
        ha="center", va="top", fontsize=6.8, color="#555555", style="italic")
save(fig, "fig_pipeline")

# ------------------------------------------------------------------ Fig 2 flowchart
fig, ax = plt.subplots(figsize=(4.8, 7.0)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
steps = [("Start: N whales, budget MaxFE", "white"), ("C1  chaotic initialisation (logistic–tent map)\nbinary: per-whale chaotic density", LIGHT),
         ("Evaluate fitness (Eq. 21); set leader X*", "white"), ("C2  chaotic a(τ), b(τ), p(τ)  (Eqs. 12–14)", LIGHT),
         ("WOA move: encircle / search / spiral\nX_new = X_ref + step  (Eqs. 1–7)", "white"),
         ("C5  binary: B_new = B_ref ⊕ [rand < |tanh(step/(R·φ(τ)))|]", LIGHT),
         ("Evaluate; update personal bests and stagnation counters", "white"),
         ("C3  Lévy step (Mantegna) for whales stagnant ≥ k iterations\nscale s₀(1−τ)exp(−d_i/d̄); greedy accept", LIGHT),
         ("C4  every T iterations: elite opposition on worst 20 %\ngreedy accept", LIGHT), ("FE < MaxFE ?", "white"), ("Return best solution", "white")]
ys = np.linspace(0.96, 0.04, len(steps))
for (t, fc), y in zip(steps, ys):
    box(ax, 0.47, y, 0.84 if len(t) > 30 else 0.5, 0.054, t, fc=fc, ec=BLUE if fc == LIGHT else DARK, fs=6.2)
for y0, y1 in zip(ys[:-1], ys[1:]):
    arrow(ax, 0.47, y0 - 0.029, 0.47, y1 + 0.029)
ax.plot([0.72, 0.97, 0.97], [ys[9], ys[9], ys[3]], color=DARK, lw=0.8)
ax.annotate("", xy=(0.895, ys[3]), xytext=(0.97, ys[3]), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=0.8))
ax.text(0.985, (ys[3] + ys[9]) / 2, "yes", fontsize=6.5, rotation=90, va="center"); ax.text(0.49, (ys[9] + ys[10]) / 2, "no", fontsize=6.5)
save(fig, "fig_flowchart")

# ------------------------------------------------------------------ CEC ablation chart
r = pd.read_csv(TAB / "E4_ablation_cec2017_D30_ranks.csv", index_col=0)["mean_rank"].sort_values()
lab = {"ACL-WOA[ACL-WOA]": "ACL-WOA (full)", "ACL-WOA[w/o C1 (random init)]": "w/o C1 (random init)",
       "ACL-WOA[C1 logistic only]": "C1 logistic map only", "ACL-WOA[w/o C2 (linear a, b=1, p=0.5)]": "w/o C2 (linear a, b=1, p=0.5)",
       "ACL-WOA[w/o C3 (no Levy)]": "w/o C3 (no Lévy)", "ACL-WOA[w/o C4 (no OBL)]": "w/o C4 (no OBL)", "ACL-WOA[w/o C1-C4]": "w/o C1–C4 (plain WOA)", "ACL-WOA[WOA + C3 only (w/o C1, C2, C4)]": "WOA + C3 only"}
wx = pd.read_csv(TAB / "E4_ablation_cec2017_D30_wilcoxon.csv").set_index("baseline")
fig, ax = plt.subplots(figsize=(3.5, 2.4))
names = [lab[i] for i in r.index]
colors = [BLUE if i == "ACL-WOA[ACL-WOA]" else GRAY for i in r.index]
ax.barh(range(len(r)), r.values, color=colors, height=0.65, edgecolor="white")
for k, (i, v) in enumerate(r.items()):
    tag = "" if i == "ACL-WOA[ACL-WOA]" else ("  worse*" if wx.loc[i, "verdict"] == "ref significantly better" else "  n.s.")
    ax.text(v + 0.05, k, f"{v:.2f}{tag}", va="center", fontsize=6.5)
ax.set_yticks(range(len(r)), names); ax.invert_yaxis(); ax.set_xlabel("mean Friedman rank over 29 functions (lower is better)")
ax.set_xlim(0, 8); ax.spines[["top", "right"]].set_visible(False)
save(fig, "fig_ablation_cec")

# ------------------------------------------------------------------ graphical abstract
n = json.load(open(TAB / "numbers.json"))
e6 = pd.DataFrame(n["E6"])
fig = plt.figure(figsize=(7.2, 3.0))
ax0 = fig.add_axes([0.0, 0.0, 0.36, 1]); ax0.axis("off"); ax0.set_xlim(0, 1); ax0.set_ylim(0, 1)
box(ax0, 0.5, 0.85, 0.9, 0.16, "OASIS-1 sMRI, 198 subjects\n4 CDR stages", fc=LIGHT)
box(ax0, 0.5, 0.60, 0.9, 0.16, "Fine-tuned CNN embeddings\n(4864 features)")
box(ax0, 0.5, 0.35, 0.9, 0.16, "ACL-WOA feature selection\nchaos + adaptive Lévy + OBL", ec=BLUE, bold=True)
box(ax0, 0.5, 0.10, 0.9, 0.16, "Subject-level 5×3 CV\nleakage-free protocol")
for y in (0.77, 0.52, 0.27):
    arrow(ax0, 0.5, y, 0.5, y - 0.09)
ax1 = fig.add_axes([0.45, 0.58, 0.52, 0.36])
sub = e6[e6.metric == "slice_acc"]
lbl = {"oasis": "OASIS-1", "kaggle4": "Kaggle 4-class"}
x = np.arange(2)
for k, (lvl, c) in enumerate([("subject-level", BLUE), ("slice-level", ORANGE)]):
    g = sub[sub.split == lvl].set_index("dataset").reindex(["oasis", "kaggle4"])
    ax1.bar(x + (k - 0.5) * 0.36, g["mean"], 0.34, color=c, label=f"{lvl} split", edgecolor="white")
    for xi, v in zip(x + (k - 0.5) * 0.36, g["mean"]):
        ax1.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
ax1.set_xticks(x, [lbl[d] for d in ["oasis", "kaggle4"]]); ax1.set_ylim(0, 1.15); ax1.set_ylabel("accuracy", fontsize=7)
ax1.legend(frameon=False, fontsize=6.5, loc="upper left", ncol=2); ax1.spines[["top", "right"]].set_visible(False)
ax1.set_title("Slice-level splits inflate accuracy", fontsize=7.5)
ax2 = fig.add_axes([0.45, 0.05, 0.52, 0.38]); ax2.axis("off")
w = {d["baseline"]: d for d in n["E1_wilcoxon"] if d["suite"] == "cec2017" and d["dim"] == 30}
txt = ("CEC2017 (D=30): ACL-WOA beats WOA, IWOA, LSWOA, CWOA\n(Holm-corrected Wilcoxon, p < 0.001) but trails MPA, SSA,\nSMA, GA, HHO (No Free Lunch).\n"
       "OASIS-1, 4 and 3 classes: selection ties other selectors;\nend-to-end CNNs remain stronger. Lévy flight (C3) is the active part.")
ax2.text(0.0, 0.95, txt, va="top", fontsize=7)
save(fig, "graphical_abstract")
print("extra figures written")

# ------------------------------------------------------------------ Fig S1 chaotic initialisation (illustration, no claims)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aclwoa.chaos import chaotic_matrix
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
for j, (kind, name) in enumerate([("random", "uniform random"), ("logistic", "logistic map (μ = 4)"), ("logistic_tent", "logistic–tent map (r = 3.8)")]):
    Z = chaotic_matrix(30, 2, kind, np.random.default_rng(1))
    axes[0, j].scatter(Z[:, 0], Z[:, 1], s=12, color=BLUE if kind == "logistic_tent" else GRAY, edgecolor="white", lw=0.4)
    axes[0, j].set_xlim(0, 1); axes[0, j].set_ylim(0, 1); axes[0, j].set_aspect("equal"); axes[0, j].set_title(name, fontsize=7.5)
    H = chaotic_matrix(200, 50, kind, np.random.default_rng(2)).ravel()
    axes[1, j].hist(H, bins=40, color=BLUE if kind == "logistic_tent" else GRAY, edgecolor="white", lw=0.3)
    axes[1, j].set_xlabel("value"); axes[1, j].spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("dimension 2 (N = 30 whales)"); axes[1, 0].set_ylabel("count (10,000 values)")
fig.tight_layout(); save(fig, "figS1_chaotic_init")
print("S1 written")
