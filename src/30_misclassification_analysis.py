"""
30_misclassification_analysis.py

Publication-quality analysis of misclassified subjects from the LOSO
classifier. Produces three figures:

  misclassification_prob_dist.pdf
      KDE density of predicted probabilities for all four outcomes
      (TP / TN / FP / FN).

  misclassification_clinical_raincloud.pdf
      Back-to-back raincloud plots comparing TP vs FN tinnitus subjects
      on four clinical variables.

  misclassification_site_shap.pdf
      Per-site FN/FP rates (dumbbell plot) and SHAP signal-strength
      comparison across all four outcomes.

Run from src/:  python 30_misclassification_analysis.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import seaborn as sns
from scipy.stats import gaussian_kde, mannwhitneyu
from scipy.ndimage import gaussian_filter1d

# ── Paths ─────────────────────────────────────────────────────────────────────
TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
CLF_DIR     = TINNORM_DIR / "clfs" / "J_bands_pli_lgbm"
SHAP_DIR    = TINNORM_DIR / "results" / "tables"
FIGURES_DIR = TINNORM_DIR / "results" / "figures" / "30_misclassification"
MATERIAL    = Path(__file__).resolve().parent.parent / "material"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors ────────────────────────────────────────────────────────────────────
C = {
    "TP": "#2171B5",   # blue  – correctly identified tinnitus
    "TN": "#238B45",   # green – correctly identified control
    "FN": "#CB181D",   # red   – missed tinnitus
    "FP": "#D94F00",   # orange – false alarm on control
}
LIGHT = {k: v + "44" for k, v in C.items()}  # 27% alpha hex
SITE_ORDER = ["austin", "dublin", "ghent", "illinois",
              "regensburg", "tuebingen", "zuerich"]

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data …")
master = pd.read_csv(MATERIAL / "master_clean.csv")
y      = np.load(CLF_DIR / "y.npy").astype(int)
y_prob = np.load(CLF_DIR / "y_prob.npy")
y_pred = np.load(CLF_DIR / "y_pred.npy").astype(int)
sv     = np.load(SHAP_DIR / "shap_values.npy")        # (544, 680, 2)

master["y_true"]        = y
master["y_pred"]        = y_pred
master["prob_tinnitus"] = y_prob
correct                 = master["y_true"] == master["y_pred"]
master["outcome"]       = np.where((master.y_true == 1) &  correct, "TP",
                          np.where((master.y_true == 0) &  correct, "TN",
                          np.where((master.y_true == 1) & ~correct, "FN", "FP")))
master["mean_abs_shap"] = np.abs(sv[:, :, 1]).mean(axis=1)

print("Outcome counts:", master["outcome"].value_counts().to_dict())

# ── Helpers ───────────────────────────────────────────────────────────────────

def _style_ax(ax, ylabel="", xlabel="", grid=True, despine=True):
    ax.set_xlabel(xlabel, fontsize=10, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=6)
    ax.tick_params(axis="both", labelsize=9, length=3, color="#888888")
    for sp in ax.spines.values():
        sp.set_color("#888888")
    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if grid:
        ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)


def _kde_curve(data, n=400, pad=0.05):
    """Return (x, kde) arrays for a KDE of data."""
    data = np.asarray(data.dropna()) if hasattr(data, "dropna") else np.asarray(data)
    if len(data) < 4:
        return None, None
    lo, hi = data.min() - pad * data.std(), data.max() + pad * data.std()
    x      = np.linspace(lo, hi, n)
    kde    = gaussian_kde(data, bw_method="scott")(x)
    return x, kde


def _half_violin(ax, data, xc, color, side="right", width=0.32, alpha=0.72):
    """Draw one half of a violin (KDE) at x-centre xc."""
    x, kde = _kde_curve(data)
    if x is None:
        return
    kde_norm = kde / kde.max() * width
    if side == "right":
        ax.fill_betweenx(x, xc, xc + kde_norm, color=color, alpha=alpha, zorder=2)
        ax.plot(xc + kde_norm, x, color=color, lw=1.5, zorder=3)
    else:
        ax.fill_betweenx(x, xc - kde_norm, xc, color=color, alpha=alpha, zorder=2)
        ax.plot(xc - kde_norm, x, color=color, lw=1.5, zorder=3)


def _strip(ax, data, xc, color, side="right", offset=0.10, s=14, alpha=0.65,
           seed=42):
    """Jittered strip plot next to a violin."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(data.dropna())
    jit  = rng.uniform(0.01, offset, size=len(vals))
    xpos = xc + jit if side == "right" else xc - jit
    ax.scatter(xpos, vals, color=color, s=s, alpha=alpha, linewidths=0,
               zorder=4, rasterized=True)


def _iqr_box(ax, data, xc, color, half_w=0.04):
    """Draw a minimal IQR box + median + whiskers at position xc."""
    vals = np.asarray(data.dropna())
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr         = q3 - q1
    lo_w        = max(vals[vals >= q1 - 1.5 * iqr].min(), vals.min())
    hi_w        = min(vals[vals <= q3 + 1.5 * iqr].max(), vals.max())
    # whiskers
    ax.plot([xc, xc], [lo_w, q1], color=color, lw=1.4, zorder=5)
    ax.plot([xc, xc], [q3, hi_w], color=color, lw=1.4, zorder=5)
    # box
    rect = plt.Rectangle((xc - half_w, q1), 2 * half_w, iqr,
                          facecolor="white", edgecolor=color, lw=1.6, zorder=5)
    ax.add_patch(rect)
    # median
    ax.plot([xc - half_w, xc + half_w], [med, med], color=color, lw=2.4, zorder=6)


def _mannwhitney_annot(ax, data_a, data_b, xc_a, xc_b, y_top, fontsize=8):
    """Draw a significance bracket + p-value between two x positions."""
    _, p = mannwhitneyu(data_a.dropna(), data_b.dropna(), alternative="two-sided")
    if p < 0.001:
        label = f"p < 0.001"
    elif p < 0.01:
        label = f"p = {p:.3f}"
    else:
        label = f"p = {p:.2f}"
    h = y_top * 0.05
    y0 = y_top + h * 0.6
    ax.plot([xc_a, xc_a, xc_b, xc_b], [y0, y0 + h, y0 + h, y0],
            color="#444444", lw=1.0)
    ax.text((xc_a + xc_b) / 2, y0 + h * 1.1, label,
            ha="center", va="bottom", fontsize=fontsize, color="#333333")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 – Predicted probability distributions
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Figure 1: probability distributions …")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
fig.subplots_adjust(wspace=0.36, left=0.08, right=0.97, top=0.92, bottom=0.13)

# First pass: compute global KDE max across both panels
global_kde_max = 0
for outcomes in [["TP", "FN"], ["TN", "FP"]]:
    for out in outcomes:
        prob = master.loc[master.outcome == out, "prob_tinnitus"]
        _, kde = _kde_curve(prob, n=500, pad=0.01)
        if kde is not None:
            global_kde_max = max(global_kde_max, kde.max())

shared_ylim = (-global_kde_max * 0.12, global_kde_max * 1.18)

for ax, (group_label, outcomes, title) in zip(
    axes,
    [
        ("Tinnitus subjects", ["TP", "FN"], "Tinnitus subjects"),
        ("Control subjects",  ["TN", "FP"], "Control subjects"),
    ],
):
    for out in outcomes:
        prob = master.loc[master.outcome == out, "prob_tinnitus"]
        x_k, kde = _kde_curve(prob, n=500, pad=0.01)
        if x_k is None:
            continue
        n = (master.outcome == out).sum()
        ax.fill_between(x_k, kde, alpha=0.22, color=C[out], zorder=2)
        ax.plot(x_k, kde, color=C[out], lw=2.0, zorder=3,
                label=f"{out}  (n={n})")
        # Rug marks
        rug_vals = prob.values
        ax.plot(rug_vals, np.full_like(rug_vals, -global_kde_max * 0.07),
                "|", color=C[out], alpha=0.4, markersize=5, lw=0.8, zorder=1)

    ax.axvline(0.5, color="#888888", lw=1.2, ls=(0, (4, 3)), zorder=4)
    ax.text(0.502, global_kde_max * 1.12,
            "Decision\nboundary", va="top", ha="left",
            fontsize=7.5, color="#666666")

    _style_ax(ax, ylabel="Density" if ax is axes[0] else "",
              xlabel="Predicted probability of tinnitus", grid=False)
    ax.spines["left"].set_visible(True)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(*shared_ylim)
    ax.set_title(title, fontsize=11, fontweight="semibold", pad=8)

fig.savefig(FIGURES_DIR / "misclassification_prob_dist.pdf",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved misclassification_prob_dist.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 – Clinical raincloud: TP vs FN (tinnitus) + TN vs FP (controls)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Figure 2: clinical raincloud …")

vars_tin  = [
    ("prob_tinnitus", "Predicted prob.\n(tinnitus)", 0.0,  1.0),
    ("THI",           "THI score",                   None, None),
    ("TFI",           "TFI score",                   None, None),
    ("PTA4_mean",     "PTA₄ mean (dB HL)",      None, None),
    ("PTA4_HF",       "HF-PTA (dB HL)",              None, None),
]
vars_ctrl = [
    ("prob_tinnitus", "Predicted prob.\n(tinnitus)", 0.0,  1.0),
    ("PTA4_mean",     "PTA₄ mean (dB HL)",      None, None),
    ("PTA4_HF",       "HF-PTA (dB HL)",              None, None),
]

tin  = master[master.y_true == 1].copy()
ctrl = master[master.y_true == 0].copy()

NCOLS = 5
fig, axes = plt.subplots(2, NCOLS, figsize=(17, 8.0))
fig.subplots_adjust(hspace=0.42, wspace=0.52,
                    left=0.08, right=0.99, top=0.96, bottom=0.09)

# Shared kwargs — mirrors 19_network_lateralization.py style
BOX_KW = dict(
    width=0.42, fliersize=0, linewidth=1.1,
    boxprops=dict(alpha=0.50),
    medianprops=dict(color="white", linewidth=2.0),
    whiskerprops=dict(linewidth=1.0, alpha=0.8),
    capprops=dict(linewidth=1.0, alpha=0.8),
)
STRIP_KW = dict(size=2.8, alpha=0.32, jitter=0.12, linewidth=0, zorder=3)

def _ax_style(ax):
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(left=False, length=3, labelsize=8)
    ax.grid(axis="y", alpha=0.12, color="#CCCCCC", linewidth=0.6,
            linestyle="--", zorder=0)
    ax.set_axisbelow(True)

def _plot_panel(ax, sub, var, label, ylo, yhi, order, palette):
    sns.boxplot(data=sub, x="outcome", y=var, order=order,
                palette=palette, ax=ax, **BOX_KW)
    sns.stripplot(data=sub, x="outcome", y=var, order=order,
                  palette=palette, ax=ax, **STRIP_KW)
    for xi, grp in enumerate(order):
        vals = sub[sub.outcome == grp][var].dropna().values
        if len(vals):
            ax.plot(xi, vals.mean(), "D", color="white",
                    markeredgecolor="#222222", markersize=6,
                    markeredgewidth=1.2, zorder=6)
    n_a = (sub.outcome == order[0]).sum()
    n_b = (sub.outcome == order[1]).sum()
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{order[0]}\n(n={n_a})", f"{order[1]}\n(n={n_b})"],
                       fontsize=9)
    ax.set_xlim(-0.55, 1.55)
    ax.set_xlabel("")
    ax.set_ylabel(label, fontsize=9, labelpad=4)
    if ylo is not None:
        ax.set_ylim(ylo, yhi)
    _ax_style(ax)

# Row 0 – Tinnitus (TP vs FN)
pal_tin = {"TP": C["TP"], "FN": C["FN"]}
for col_i, (var, label, ylo, yhi) in enumerate(vars_tin):
    _plot_panel(axes[0, col_i],
                tin[["outcome", var]].dropna(),
                var, label, ylo, yhi, ["TP", "FN"], pal_tin)

# Row 1 – Controls (TN vs FP)
pal_ctrl = {"TN": C["TN"], "FP": C["FP"]}
for col_i, (var, label, ylo, yhi) in enumerate(vars_ctrl):
    _plot_panel(axes[1, col_i],
                ctrl[["outcome", var]].dropna(),
                var, label, ylo, yhi, ["TN", "FP"], pal_ctrl)

for col_i in range(len(vars_ctrl), NCOLS):
    axes[1, col_i].set_visible(False)

# Row annotations on leftmost ylabel
axes[0, 0].set_ylabel("Tinnitus subjects\nPredicted prob.\n(tinnitus)",
                       fontsize=9, labelpad=4)
axes[1, 0].set_ylabel("Control subjects\nPredicted prob.\n(tinnitus)",
                       fontsize=9, labelpad=4)

fig.savefig(FIGURES_DIR / "misclassification_clinical_raincloud.pdf",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved misclassification_clinical_raincloud.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 – Site-level rates (dumbbell) + SHAP signal strength
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Figure 3: site rates + SHAP signal …")

site_stats = (
    master.groupby("site", group_keys=False)
    .apply(lambda g: pd.Series({
        "FN_rate": (g.outcome == "FN").sum() / (g.y_true == 1).sum(),
        "FP_rate": (g.outcome == "FP").sum() / (g.y_true == 0).sum(),
        "FN_n":    (g.outcome == "FN").sum(),
        "FP_n":    (g.outcome == "FP").sum(),
        "n_tin":   (g.y_true == 1).sum(),
        "n_ctrl":  (g.y_true == 0).sum(),
    }))
    .reset_index()
)
site_stats["site_idx"] = site_stats["site"].map(
    {s: i for i, s in enumerate(SITE_ORDER)})
site_stats = site_stats.sort_values("site_idx")

fig, (ax_site, ax_shap) = plt.subplots(
    1, 2, figsize=(13, 5.0), constrained_layout=True,
    gridspec_kw={"width_ratios": [1.7, 1]})

# ── Dumbbell plot: FN rate & FP rate per site ─────────────────────────────
y_pos = np.arange(len(SITE_ORDER))

for _, row in site_stats.iterrows():
    yi = SITE_ORDER.index(row["site"])
    ax_site.plot([row["FN_rate"], row["FP_rate"]], [yi, yi],
                 color="#CCCCCC", lw=2.0, zorder=1)
    ax_site.scatter(row["FN_rate"], yi,
                    s=70 + row["FN_n"] * 1.5, marker="o",
                    color=C["FN"], zorder=3, edgecolors="white", linewidths=0.8)
    ax_site.scatter(row["FP_rate"], yi,
                    s=70 + row["FP_n"] * 1.5, marker="D",
                    color=C["FP"], zorder=3, edgecolors="white", linewidths=0.8)

# Mean reference lines
for rate, out in [(site_stats.FN_rate.mean(), "FN"),
                  (site_stats.FP_rate.mean(), "FP")]:
    ax_site.axvline(rate, color=C[out], lw=1.2, ls=(0, (5, 3)), alpha=0.6, zorder=0)

# Auto xlim with padding around actual data range
all_rates = np.concatenate([site_stats.FN_rate.values, site_stats.FP_rate.values])
xpad = (all_rates.max() - all_rates.min()) * 0.14
ax_site.set_xlim(max(0.0, all_rates.min() - xpad), all_rates.max() + xpad)

ax_site.set_yticks(y_pos)
ax_site.set_yticklabels([s.capitalize() for s in SITE_ORDER], fontsize=9.5)
ax_site.set_xlabel("Misclassification rate", fontsize=10, labelpad=6)
for sp in ["top", "right"]:
    ax_site.spines[sp].set_visible(False)
ax_site.spines["left"].set_color("#CCCCCC")
ax_site.spines["bottom"].set_color("#CCCCCC")
ax_site.tick_params(labelsize=9, length=3)
ax_site.xaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
ax_site.set_axisbelow(True)
ax_site.invert_yaxis()

# Combined legend: color + marker + size
legend_handles = [
    ax_site.scatter([], [], s=90, marker="o", color=C["FN"],
                    edgecolors="white", linewidths=0.8, label="FN rate"),
    ax_site.scatter([], [], s=90, marker="D", color=C["FP"],
                    edgecolors="white", linewidths=0.8, label="FP rate"),
]
ax_site.legend(handles=legend_handles, frameon=False, fontsize=9, loc="lower right")

# ── SHAP signal strength per outcome — seaborn style (matches script 19) ──
shap_order  = ["TP", "TN", "FN", "FP"]
shap_df     = master[["outcome", "mean_abs_shap"]].copy()
shap_palette = {k: C[k] for k in shap_order}

sns.boxplot(data=shap_df, x="outcome", y="mean_abs_shap", order=shap_order,
            palette=shap_palette, ax=ax_shap, **BOX_KW)
sns.stripplot(data=shap_df, x="outcome", y="mean_abs_shap", order=shap_order,
              palette=shap_palette, ax=ax_shap, **STRIP_KW)

for xi, out in enumerate(shap_order):
    vals = master.loc[master.outcome == out, "mean_abs_shap"].values
    ax_shap.plot(xi, vals.mean(), "D", color="white",
                 markeredgecolor="#222222", markersize=6,
                 markeredgewidth=1.2, zorder=6)

n_labels = [f"{o}\n(n={(master.outcome==o).sum()})" for o in shap_order]
ax_shap.set_xticks(range(len(shap_order)))
ax_shap.set_xticklabels(n_labels, fontsize=8)
ax_shap.set_xlim(-0.4, len(shap_order) - 0.6)
ax_shap.set_xlabel("")
ax_shap.set_ylabel("Mean |SHAP| value", fontsize=9, labelpad=4)
_ax_style(ax_shap)


fig.savefig(FIGURES_DIR / "misclassification_site_shap.pdf",
            dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved misclassification_site_shap.pdf")

print("\nAll figures saved to:", FIGURES_DIR)
