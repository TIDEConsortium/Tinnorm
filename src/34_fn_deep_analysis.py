"""
34_fn_deep_analysis.py

Deep analysis of the false-negative (FN) tinnitus subgroup using three
complementary analytical lenses:

  fn_signed_shap.pdf      — signed SHAP direction (FN vs TP vs TN) for top features
  fn_discriminant.pdf     — projection onto the TP–TN linear discriminant axis
  fn_prob_correlates.pdf  — prob_tinnitus as a continuous outcome within tinnitus
  fn_umap_all.pdf         — UMAP of all 544 subjects; FN location highlighted

Key verified findings driving this analysis:
  - FN median pred. prob = 0.17 (not near boundary)
  - Pars orbitalis-rh theta signed SHAP: TP=+2.65, FN=−0.93, TN=−1.79
  - Discriminant axis: TP=+1.66, FN=−0.47 (control side), TN=−1.41
  - prob ~ PTA4_HF: r=0.249 (p<0.0001); prob ~ THI: r=−0.015 (p=0.81)

Run from src/:  python 34_fn_deep_analysis.py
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
import seaborn as sns
from scipy.stats import spearmanr, gaussian_kde
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

try:
    import umap as umap_lib
    HAVE_UMAP = True
except ImportError:
    HAVE_UMAP = False
    print("umap-learn not found — Figure 4 will be skipped")

# ── Paths ─────────────────────────────────────────────────────────────────────
TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
CLF_DIR     = TINNORM_DIR / "clfs" / "J_bands_pli_lgbm"
SHAP_DIR    = TINNORM_DIR / "results" / "tables"
FIGURES_DIR = TINNORM_DIR / "results" / "figures" / "34_fn_deep"
MATERIAL    = Path(__file__).resolve().parent.parent / "material"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors (match script 30/33) ───────────────────────────────────────────────
C = {
    "TP": "#2171B5",
    "FN": "#CB181D",
    "TN": "#238B45",
    "FP": "#D94F00",
}

BOX_KW = dict(
    width=0.38, fliersize=0, linewidth=1.1,
    boxprops=dict(alpha=0.50),
    medianprops=dict(color="white", linewidth=2.0),
    whiskerprops=dict(linewidth=1.0, alpha=0.8),
    capprops=dict(linewidth=1.0, alpha=0.8),
)
STRIP_KW = dict(size=2.5, alpha=0.30, jitter=0.12, linewidth=0, zorder=3)

# ── Load core data ─────────────────────────────────────────────────────────────
print("Loading data …")
master      = pd.read_csv(MATERIAL / "master_clean.csv")
y           = np.load(CLF_DIR / "y.npy").astype(int)
y_prob      = np.load(CLF_DIR / "y_prob.npy")
y_pred      = np.load(CLF_DIR / "y_pred.npy").astype(int)
sv          = np.load(SHAP_DIR / "shap_values.npy")          # (544, 680, 2)
feat_names  = np.load(SHAP_DIR / "shap_feature_names.npy", allow_pickle=True)

master["y_true"]        = y
master["y_pred"]        = y_pred
master["prob_tinnitus"] = y_prob
correct                 = master["y_true"] == master["y_pred"]
master["outcome"]       = np.where((master.y_true == 1) &  correct, "TP",
                          np.where((master.y_true == 0) &  correct, "TN",
                          np.where((master.y_true == 1) & ~correct, "FN", "FP")))
master["mean_abs_shap"] = np.abs(sv[:, :, 1]).mean(axis=1)

fn_idx  = master.index[master.outcome == "FN"].tolist()
tp_idx  = master.index[master.outcome == "TP"].tolist()
tn_idx  = master.index[master.outcome == "TN"].tolist()
fp_idx  = master.index[master.outcome == "FP"].tolist()

print("Outcome counts:", master["outcome"].value_counts().to_dict())

# ── PCA-50 of signed SHAP (used for axes 2 and 4) ─────────────────────────────
print("Computing PCA-50 …")
shap1    = sv[:, :, 1]        # signed class-1 SHAP
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(shap1)
pca      = PCA(n_components=50, random_state=42)
X_pca    = pca.fit_transform(X_scaled)

# Discriminant axis (unit vector TN_centroid → TP_centroid)
tp_c    = X_pca[tp_idx].mean(axis=0)
tn_c    = X_pca[tn_idx].mean(axis=0)
axis    = tp_c - tn_c
axis   /= np.linalg.norm(axis)
proj    = X_pca @ axis          # scalar per subject
master["disc_proj"] = proj

for grp, idx in [("TP", tp_idx), ("FN", fn_idx), ("TN", tn_idx)]:
    p = proj[idx]
    print(f"  Discriminant proj {grp}: mean={p.mean():.3f}, SD={p.std():.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Signed SHAP direction: FN vs TP vs TN for top 15 features
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 1: signed SHAP direction …")

mean_tp  = shap1[tp_idx].mean(axis=0)
mean_fn  = shap1[fn_idx].mean(axis=0)
mean_tn  = shap1[tn_idx].mean(axis=0)

# Rank by absolute signed difference (TP − FN) so we capture the reversal
diff_tp_fn = np.abs(mean_tp - mean_fn)
top_idx    = np.argsort(diff_tp_fn)[::-1][:15]

def _shorten(name):
    s = str(name)
    for b, sym in [("theta","θ"),("alpha","α"),("beta","β"),("delta","δ"),
                   ("gamma","γ"),("hgamma","hγ")]:
        s = s.replace(f"_{b}", f" {sym}")
    s = s.replace("-rh", "-R").replace("-lh", "-L")
    return s[:40]

readable = [_shorten(feat_names[i]) for i in top_idx]
groups   = ["TP", "FN", "TN"]
palette  = {g: C[g] for g in groups}

# Build long-form dataframe for the 15 features
rows = []
for fi, feat_i in enumerate(top_idx):
    for grp, idx in [("TP", tp_idx), ("FN", fn_idx), ("TN", tn_idx)]:
        for val in shap1[idx, feat_i]:
            rows.append({"feature": readable[fi], "feat_rank": fi,
                         "SHAP": val, "group": grp})
shap_df = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(14, 7.5))
fig.subplots_adjust(left=0.30, right=0.97, top=0.93, bottom=0.10)

# Manual grouped violin approach (3 groups per feature)
n_feat  = len(top_idx)
offsets = {"TP": -0.28, "FN": 0.0, "TN": 0.28}
width   = 0.22

for fi in range(n_feat):
    feat_label = readable[fi]
    for grp in groups:
        xc   = fi + offsets[grp]
        vals = shap_df[(shap_df.feat_rank == fi) & (shap_df.group == grp)]["SHAP"].values

        if len(vals) < 4:
            continue
        from scipy.stats import gaussian_kde as gkde
        kde = gkde(vals, bw_method="scott")
        lo, hi = vals.min(), vals.max()
        y_kde = np.linspace(lo, hi, 200)
        k_vals = kde(y_kde)
        k_norm = k_vals / k_vals.max() * width * 0.9

        ax.fill_betweenx(y_kde, xc - k_norm, xc + k_norm,
                         color=C[grp], alpha=0.45, zorder=2)
        ax.plot(xc - k_norm, y_kde, color=C[grp], lw=0.9, zorder=3)
        ax.plot(xc + k_norm, y_kde, color=C[grp], lw=0.9, zorder=3)

        # Median line
        med = np.median(vals)
        ax.plot([xc - width * 0.5, xc + width * 0.5], [med, med],
                color=C[grp], lw=2.0, zorder=5)

        # Strip
        rng  = np.random.default_rng(42 + fi)
        jit  = rng.uniform(-width * 0.35, width * 0.35, size=len(vals))
        ax.scatter(xc + jit, vals, color=C[grp], s=5, alpha=0.25,
                   linewidths=0, zorder=4)

ax.axhline(0, color="#555555", lw=1.2, ls="--", zorder=6, label="SHAP = 0")
ax.set_xticks(range(n_feat))
ax.set_xticklabels(readable, rotation=40, ha="right", fontsize=8.5)
ax.set_ylabel("Signed SHAP (class: tinnitus)", fontsize=10, labelpad=6)
ax.set_title("Signed SHAP direction: TP vs FN vs TN\n"
             "(positive = pushes toward tinnitus prediction; negative = toward control)",
             fontsize=10.5, fontweight="semibold", pad=8)

handles = [mpatches.Patch(color=C[g], label=f"{g} (n={len(master[master.outcome==g])})")
           for g in groups]
handles.append(plt.Line2D([0], [0], color="#555555", ls="--", lw=1.2, label="SHAP = 0"))
ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper right")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")
ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.tick_params(axis="both", labelsize=8.5, length=3)

fig.savefig(FIGURES_DIR / "fn_signed_shap.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_signed_shap.pdf")

# Verify key feature
theta_i = 399
for grp, idx in [("TP", tp_idx), ("FN", fn_idx), ("TN", tn_idx)]:
    v = shap1[idx, theta_i]
    print(f"  Verification — parsorbitalis-rh_theta SHAP {grp}: "
          f"mean={v.mean():.3f}, pos%={(v>0).mean()*100:.0f}%")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Discriminant axis projection
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 2: discriminant axis projection …")

def _kde_curve(data, n=400):
    data = np.asarray(data)
    if len(data) < 4:
        return None, None
    lo = data.min() - 0.5 * data.std()
    hi = data.max() + 0.5 * data.std()
    x  = np.linspace(lo, hi, n)
    kde = gaussian_kde(data, bw_method="scott")(x)
    return x, kde

fig, (ax_kde, ax_rain) = plt.subplots(1, 2, figsize=(13, 5.0),
                                       gridspec_kw={"width_ratios": [1.7, 1]})
fig.subplots_adjust(wspace=0.38, left=0.07, right=0.97, top=0.92, bottom=0.12)

# Panel A: overlapping KDE densities
groups_plot = [("TN", tn_idx), ("FN", fn_idx), ("TP", tp_idx)]
global_max  = 0
for grp, idx in groups_plot:
    _, kde = _kde_curve(proj[idx])
    if kde is not None:
        global_max = max(global_max, kde.max())

for grp, idx in groups_plot:
    p   = proj[idx]
    x_k, kde = _kde_curve(p)
    if x_k is None:
        continue
    n_grp = len(idx)
    ax_kde.fill_between(x_k, kde, alpha=0.22, color=C[grp], zorder=2)
    ax_kde.plot(x_k, kde, color=C[grp], lw=2.2, zorder=3,
                label=f"{grp} (n={n_grp})")
    # Mean line
    ax_kde.axvline(p.mean(), color=C[grp], lw=1.4, ls=":", zorder=4, alpha=0.85)
    # Rug
    ax_kde.plot(p, np.full(len(p), -global_max * 0.06),
                "|", color=C[grp], alpha=0.35, markersize=5, lw=0.8, zorder=1)

# Midpoint between TP and TN means
mid = (proj[tp_idx].mean() + proj[tn_idx].mean()) / 2
ax_kde.axvline(mid, color="#888888", lw=1.0, ls=(0, (4, 4)), zorder=3,
               label=f"TP–TN midpoint ({mid:.2f})")

ax_kde.set_xlim(proj.min() - 1, proj.max() + 1)
ax_kde.set_ylim(-global_max * 0.14, global_max * 1.18)
ax_kde.set_xlabel("Discriminant axis projection\n(TN centroid → TP centroid)",
                  fontsize=10, labelpad=6)
ax_kde.set_ylabel("Density", fontsize=10, labelpad=6)
ax_kde.set_title("Neural signature along the control–tinnitus axis",
                 fontsize=10.5, fontweight="semibold", pad=8)
ax_kde.legend(frameon=False, fontsize=9, loc="upper left")
ax_kde.spines["top"].set_visible(False)
ax_kde.spines["right"].set_visible(False)
ax_kde.spines["left"].set_color("#CCCCCC")
ax_kde.spines["bottom"].set_color("#CCCCCC")
ax_kde.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
ax_kde.set_axisbelow(True)
ax_kde.tick_params(labelsize=9, length=3)

# Panel B: raincloud (half-violin + strip + box) — 3 groups
order   = ["TP", "FN", "TN"]
y_disc  = "disc_proj"
plot_df = master[master.outcome.isin(["TP","FN","TN"])][["outcome", y_disc]].copy()
pal     = {g: C[g] for g in order}
sns.boxplot(data=plot_df, x="outcome", y=y_disc, order=order,
            palette=pal, ax=ax_rain, **BOX_KW)
sns.stripplot(data=plot_df, x="outcome", y=y_disc, order=order,
              palette=pal, ax=ax_rain, **STRIP_KW)
for xi, grp in enumerate(order):
    vals = plot_df[plot_df.outcome == grp][y_disc].values
    ax_rain.plot(xi, vals.mean(), "D", color="white",
                 markeredgecolor="#222", markersize=6, markeredgewidth=1.2, zorder=6)
    ax_rain.text(xi, vals.mean() + 0.3, f"{vals.mean():.2f}",
                 ha="center", va="bottom", fontsize=8, color=C[grp])

ax_rain.axhline(mid, color="#888888", lw=1.0, ls=(0, (4, 4)), zorder=3)
ax_rain.set_xlabel("")
ax_rain.set_ylabel("Discriminant projection", fontsize=9, labelpad=4)
n_labels = [f"{g}\n(n={(master.outcome==g).sum()})" for g in order]
ax_rain.set_xticklabels(n_labels, fontsize=9)
for sp in ["top", "right", "left"]:
    ax_rain.spines[sp].set_visible(False)
ax_rain.spines["bottom"].set_color("#CCCCCC")
ax_rain.tick_params(left=False, length=3, labelsize=9)
ax_rain.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6,
                   linestyle="--", zorder=0)
ax_rain.set_axisbelow(True)

fig.savefig(FIGURES_DIR / "fn_discriminant.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_discriminant.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — prob_tinnitus as continuous outcome within tinnitus
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 3: prob_tinnitus correlates …")

tin = master[master.y_true == 1].copy()

scatter_vars = [
    ("PTA4_HF",       "HF-PTA (dB HL)",        True),
    ("PTA4_mean",     "PTA₄ mean (dB HL)",      True),
    ("age",           "Age (years)",             True),
    ("THI",           "THI score",               False),
    ("TFI",           "TFI score",               False),
    ("mean_abs_shap", "Mean |SHAP|",             True),  # positive control
]

fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
fig.subplots_adjust(hspace=0.44, wspace=0.38,
                    left=0.09, right=0.98, top=0.93, bottom=0.09)

for ax_i, (col, label, _) in enumerate(scatter_vars):
    ax  = axes[ax_i // 3, ax_i % 3]
    sub = tin[["outcome", "prob_tinnitus", col]].dropna()

    for grp in ["TP", "FN"]:
        mask = sub.outcome == grp
        ax.scatter(sub.loc[mask, col], sub.loc[mask, "prob_tinnitus"],
                   color=C[grp], s=20, alpha=0.55, linewidths=0, zorder=3,
                   label=f"{grp} (n={mask.sum()})")

    # Regression line (all tinnitus)
    x_vals = sub[col].values
    y_vals = sub["prob_tinnitus"].values
    if len(x_vals) > 10:
        m, b = np.polyfit(x_vals, y_vals, 1)
        x_fit = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_fit, m * x_fit + b, color="#444444", lw=1.4, ls="-", zorder=4)

    # Spearman r
    r, p = spearmanr(x_vals, y_vals)
    sig  = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    ax.text(0.97, 0.06, f"r = {r:.3f}  {sig}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color="#222222")

    ax.axhline(0.5, color="#888888", lw=1.0, ls="--", zorder=2, alpha=0.7)
    ax.set_xlabel(label, fontsize=9.5, labelpad=4)
    ax.set_ylabel("Predicted prob. (tinnitus)" if ax_i % 3 == 0 else "",
                  fontsize=9, labelpad=4)
    ax.set_ylim(-0.04, 1.06)

    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(labelsize=8.5, length=3)
    ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    if ax_i == 0:
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")

# Row labels
axes[0, 0].set_title("Hearing & demographics",
                     fontsize=9.5, fontweight="semibold", pad=6, loc="left")
axes[1, 0].set_title("Distress & model signal",
                     fontsize=9.5, fontweight="semibold", pad=6, loc="left")
fig.suptitle("Predicted tinnitus probability as a continuous neurobiological dimension\n"
             "(all tinnitus subjects, n=268)",
             fontsize=10.5, fontweight="semibold", y=0.98)

fig.savefig(FIGURES_DIR / "fn_prob_correlates.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_prob_correlates.pdf")
print(f"  Verification — prob ~ PTA4_HF: r={spearmanr(tin['PTA4_HF'].dropna(), tin.loc[tin['PTA4_HF'].notna(),'prob_tinnitus'])[0]:.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — All-subject UMAP: where do FN subjects sit?
# ══════════════════════════════════════════════════════════════════════════════
if HAVE_UMAP:
    print("\nFigure 4: all-subject UMAP …")
    reducer = umap_lib.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                             random_state=42)
    X_umap  = reducer.fit_transform(X_pca)   # (544, 2)
    master["umap1"] = X_umap[:, 0]
    master["umap2"] = X_umap[:, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.subplots_adjust(wspace=0.34, left=0.05, right=0.96, top=0.92, bottom=0.11)

    # Panel A: by outcome group; FN on top
    plot_order = [("TN", tn_idx, 14, 0.55), ("FP", fp_idx, 14, 0.60),
                  ("TP", tp_idx, 14, 0.60), ("FN", fn_idx, 28, 0.90)]
    for grp, idx, sz, al in plot_order:
        ec = "black" if grp == "FN" else "none"
        lw = 0.6 if grp == "FN" else 0
        ax1.scatter(X_umap[idx, 0], X_umap[idx, 1],
                    color=C[grp], s=sz, alpha=al, linewidths=lw,
                    edgecolors=ec, zorder=3 if grp == "FN" else 2,
                    label=f"{grp} (n={len(idx)})")

    ax1.set_title("All subjects by classification outcome",
                  fontsize=10.5, fontweight="semibold", pad=7)
    ax1.legend(frameon=False, fontsize=9, markerscale=1.3, loc="best")

    # Panel B: continuous prob_tinnitus; FN outlined
    sc = ax2.scatter(X_umap[:, 0], X_umap[:, 1],
                     c=master["prob_tinnitus"].values,
                     cmap="RdBu_r", vmin=0, vmax=1,
                     s=14, alpha=0.65, linewidths=0, zorder=2)
    # Overlay FN with black border
    ax2.scatter(X_umap[fn_idx, 0], X_umap[fn_idx, 1],
                facecolors="none", edgecolors="black", s=38,
                linewidths=0.8, zorder=4, label=f"FN (n={len(fn_idx)})")
    cb = fig.colorbar(sc, ax=ax2, shrink=0.80, pad=0.02)
    cb.set_label("Predicted prob. (tinnitus)", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    ax2.legend(frameon=False, fontsize=9, loc="best")
    ax2.set_title("Continuous predicted probability", fontsize=10.5,
                  fontweight="semibold", pad=7)

    for ax in (ax1, ax2):
        ax.set_xlabel("UMAP-1", fontsize=9, labelpad=4)
        ax.set_ylabel("UMAP-2", fontsize=9, labelpad=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8, length=3)

    fig.suptitle("UMAP embedding of all 544 subjects (PCA-50 signed SHAP space)",
                 fontsize=11, fontweight="semibold", y=0.99)
    fig.savefig(FIGURES_DIR / "fn_umap_all.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  saved fn_umap_all.pdf")
else:
    print("  Skipping Figure 4 (umap-learn not available)")

print(f"\nAll figures saved to: {FIGURES_DIR}")
