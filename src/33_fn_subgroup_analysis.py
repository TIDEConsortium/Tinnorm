"""
33_fn_subgroup_analysis.py

Deep characterisation of the false-negative (FN) tinnitus subgroup:
tinnitus patients whose brain activity pattern resembles healthy controls.

Produces four figure groups saved to results/figures/33_fn_subgroup/:
  fn_clinical_effects.pdf      — forest plot of clinical effect sizes (FN vs TP)
  fn_shap_missing_features.pdf — top 20 features most absent in FN subjects
  fn_shap_scatter.pdf          — scatter of mean |SHAP| TP vs FN per feature
  fn_global_deviation.pdf      — EDI and deviation count by modality (FN vs TP)
  fn_cluster_silhouette.pdf    — silhouette scores for K-means k=2–4
  fn_cluster_umap.pdf          — UMAP of tinnitus SHAP space (3-panel)
  fn_cluster_fn_rate.pdf       — FN% per cluster
  fn_cluster_clinical.pdf      — clinical variables per cluster

Run from src/:  python 33_fn_subgroup_analysis.py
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
from scipy.stats import mannwhitneyu, wilcoxon, chi2_contingency, ranksums
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

try:
    import umap
    HAVE_UMAP = True
except ImportError:
    HAVE_UMAP = False
    print("umap-learn not available — UMAP figure will be skipped")

# ── Paths ─────────────────────────────────────────────────────────────────────
TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
CLF_DIR     = TINNORM_DIR / "clfs" / "J_bands_pli_lgbm"
SHAP_DIR    = TINNORM_DIR / "results" / "tables"
FIGURES_DIR = TINNORM_DIR / "results" / "figures" / "33_fn_subgroup"
MATERIAL    = Path(__file__).resolve().parent.parent / "material"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors (match script 30 conventions) ──────────────────────────────────────
C = {
    "TP": "#2171B5",
    "FN": "#CB181D",
}
CLUSTER_PALETTE = ["#4E79A7", "#F28E2B", "#59A14F", "#B07AA1"]

# ── Load core data ─────────────────────────────────────────────────────────────
print("Loading data …")
master = pd.read_csv(MATERIAL / "master_clean.csv")
y      = np.load(CLF_DIR / "y.npy").astype(int)
y_prob = np.load(CLF_DIR / "y_prob.npy")
y_pred = np.load(CLF_DIR / "y_pred.npy").astype(int)
sv     = np.load(SHAP_DIR / "shap_values.npy")          # (544, 680, 2)
feat_names = np.load(SHAP_DIR / "shap_feature_names.npy", allow_pickle=True)

master["y_true"]        = y
master["y_pred"]        = y_pred
master["prob_tinnitus"] = y_prob
correct                 = master["y_true"] == master["y_pred"]
master["outcome"]       = np.where((master.y_true == 1) &  correct, "TP",
                          np.where((master.y_true == 0) &  correct, "TN",
                          np.where((master.y_true == 1) & ~correct, "FN", "FP")))
master["mean_abs_shap"] = np.abs(sv[:, :, 1]).mean(axis=1)

tin  = master[master.y_true == 1].copy().reset_index(drop=True)
fn   = master[master.outcome == "FN"].copy().reset_index(drop=True)
tp   = master[master.outcome == "TP"].copy().reset_index(drop=True)

n_fn = len(fn)
n_tp = len(tp)
print(f"Outcome counts: {master['outcome'].value_counts().to_dict()}")
print(f"FN n={n_fn}, TP n={n_tp}")


# ── Style helper ──────────────────────────────────────────────────────────────
def _ax_style(ax, ylabel="", xlabel=""):
    ax.set_xlabel(xlabel, fontsize=10, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=6)
    ax.tick_params(axis="both", labelsize=9, length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 1 — Extended clinical profile: forest plot of effect sizes
# ══════════════════════════════════════════════════════════════════════════════
print("\nAnalysis 1: clinical effect sizes …")

def _cohens_d(a, b):
    """Cohen's d (a − b direction). Negative d = FN < TP."""
    a, b = np.asarray(a.dropna()), np.asarray(b.dropna())
    n_a, n_b = len(a), len(b)
    s_pool = np.sqrt(((n_a - 1) * a.std(ddof=1)**2 + (n_b - 1) * b.std(ddof=1)**2)
                     / (n_a + n_b - 2))
    return (a.mean() - b.mean()) / s_pool if s_pool > 0 else 0.0

def _bootstrap_ci(a, b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a.dropna()), np.asarray(b.dropna())
    boot = [_cohens_d(
        pd.Series(rng.choice(a, len(a), replace=True)),
        pd.Series(rng.choice(b, len(b), replace=True))
    ) for _ in range(n_boot)]
    return np.percentile(boot, [2.5, 97.5])

cont_vars = [
    ("age",       "Age (years)"),
    ("PTA4_mean", "PTA₄ mean (dB HL)"),
    ("PTA4_HF",   "HF-PTA (dB HL)"),
    ("THI",       "THI score"),
    ("TFI",       "TFI score"),
]

ds, cis, ps, labels = [], [], [], []
for col, label in cont_vars:
    a = fn[col].dropna()
    b = tp[col].dropna()
    if len(a) < 5 or len(b) < 5:
        continue
    d   = _cohens_d(a, b)
    ci  = _bootstrap_ci(a, b)
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    ds.append(d)
    cis.append(ci)
    ps.append(p)
    labels.append(label)

# FDR correction
_, ps_fdr, _, _ = multipletests(ps, method="fdr_bh")

# Sex: chi-squared (2×2 contingency: group × sex)
sex_fn = fn["sex"].dropna().values
sex_tp = tp["sex"].dropna().values
n_f_fn = (sex_fn == 2.0).sum()
n_m_fn = (sex_fn == 1.0).sum()
n_f_tp = (sex_tp == 2.0).sum()
n_m_tp = (sex_tp == 1.0).sum()
ct_arr = np.array([[n_f_fn, n_m_fn], [n_f_tp, n_m_tp]])
if ct_arr.min() >= 1:
    _, p_sex, _, _ = chi2_contingency(ct_arr)
    pct_f_fn = n_f_fn / len(sex_fn) * 100
    pct_f_tp = n_f_tp / len(sex_tp) * 100
    sex_row = (pct_f_fn, pct_f_tp, p_sex)
else:
    sex_row = None

fig, ax = plt.subplots(figsize=(8, 4.5))
fig.subplots_adjust(left=0.34, right=0.95, top=0.93, bottom=0.12)

y_pos = np.arange(len(labels))

for i, (d, ci, p_fdr, label) in enumerate(zip(ds, cis, ps_fdr, labels)):
    color = "#CB181D" if p_fdr < 0.05 else "#999999"
    ax.errorbar(d, i, xerr=[[d - ci[0]], [ci[1] - d]],
                fmt="o", color=color, ecolor=color, elinewidth=1.4,
                capsize=4, capthick=1.4, markersize=7, zorder=4)
    sig = "**" if p_fdr < 0.01 else ("*" if p_fdr < 0.05 else "ns")
    ax.text(max(ci[1], 0) + 0.04, i, sig,
            va="center", ha="left", fontsize=8, color=color)

ax.axvline(0, color="#444444", lw=1.2, ls="--", zorder=3)
ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlabel("Cohen's d   (FN − TP)", fontsize=10, labelpad=6)
ax.set_title("Clinical differences: FN vs TP tinnitus patients", fontsize=11,
             fontweight="semibold", pad=8)

# Direction annotations
d_range = max(abs(d) for d in ds)
ax.set_xlim(-(d_range * 1.6 + 0.15), d_range * 1.6 + 0.25)
ax.text(-d_range * 1.5, -0.85, "← FN lower", ha="left", va="center",
        fontsize=8, color="#666666", style="italic")
ax.text(d_range * 1.5, -0.85, "FN higher →", ha="right", va="center",
        fontsize=8, color="#666666", style="italic")

# Sex note
if sex_row:
    note = (f"Sex (% female): FN={pct_f_fn:.0f}%, TP={pct_f_tp:.0f}%  "
            f"χ² p={p_sex:.3f}")
    ax.text(0, -1.35, note, ha="center", va="center", fontsize=8.5,
            color="#444444", transform=ax.transData)

ax.invert_yaxis()
_ax_style(ax)
ax.spines["left"].set_visible(False)
ax.tick_params(left=False)

fig.savefig(FIGURES_DIR / "fn_clinical_effects.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_clinical_effects.pdf")
for label, d, ci, p_fdr in zip(labels, ds, cis, ps_fdr):
    print(f"  {label}: d={d:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  p_fdr={p_fdr:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 2 — Per-feature SHAP: what brain signal is absent in FN subjects?
# ══════════════════════════════════════════════════════════════════════════════
print("\nAnalysis 2: per-feature SHAP comparison …")

fn_idx = master.index[master.outcome == "FN"].tolist()
tp_idx = master.index[master.outcome == "TP"].tolist()

shap_fn = np.abs(sv[fn_idx, :, 1])   # (n_fn, 680)
shap_tp = np.abs(sv[tp_idx, :, 1])   # (n_tp, 680)

mean_fn  = shap_fn.mean(axis=0)
mean_tp  = shap_tp.mean(axis=0)
diff     = mean_tp - mean_fn          # positive = feature more present in TP

pvals = np.array([
    ranksums(shap_tp[:, f], shap_fn[:, f]).pvalue
    for f in range(sv.shape[1])
])
_, pvals_fdr, _, _ = multipletests(pvals, method="fdr_bh")

order = np.argsort(diff)[::-1]       # ranked by TP-FN difference

# Figure 2a — horizontal bar chart top 20
TOP_N = 20
top_idx   = order[:TOP_N]
top_names = feat_names[top_idx]
top_diff  = diff[top_idx]
top_pfdr  = pvals_fdr[top_idx]

def _short_label(name):
    """Convert band-feature name to readable label."""
    parts = str(name).split("_")
    band_map = {"delta": "δ", "theta": "θ", "alpha": "α",
                "beta": "β", "gamma": "γ", "hgamma": "hγ"}
    for b, sym in band_map.items():
        if b in parts:
            roi = "_".join(p for p in parts if p != b and p not in
                           ("pli", "plv", "coh", "power", "regional", "global"))
            return f"{roi.replace('_', '-')} {sym}"
    return str(name)[:35]

readable = [_short_label(n) for n in top_names]
colors   = [C["FN"] if p < 0.05 else "#BBBBBB" for p in top_pfdr]

fig, ax = plt.subplots(figsize=(8, 6.5))
fig.subplots_adjust(left=0.38, right=0.95, top=0.93, bottom=0.10)
y_pos = np.arange(TOP_N)

bars = ax.barh(y_pos, top_diff, color=colors, edgecolor="none",
               height=0.65, zorder=3)
ax.axvline(0, color="#444444", lw=1.0, zorder=4)
ax.set_yticks(y_pos)
ax.set_yticklabels(readable, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Mean |SHAP| difference  (TP − FN)", fontsize=10, labelpad=6)
ax.set_title("Features most absent in FN subjects", fontsize=11,
             fontweight="semibold", pad=8)

sig_patch = mpatches.Patch(color=C["FN"],   label="FDR-significant (p < 0.05)")
ns_patch  = mpatches.Patch(color="#BBBBBB", label="Not significant")
ax.legend(handles=[sig_patch, ns_patch], frameon=False, fontsize=8.5,
          loc="lower right")

_ax_style(ax)
ax.spines["left"].set_visible(False)
ax.tick_params(left=False)

fig.savefig(FIGURES_DIR / "fn_shap_missing_features.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_shap_missing_features.pdf")

# Figure 2b — scatter TP vs FN mean |SHAP| per feature
fig, ax = plt.subplots(figsize=(6, 5.5))
fig.subplots_adjust(left=0.14, right=0.95, top=0.93, bottom=0.12)

log_p = -np.log10(pvals_fdr + 1e-10)
sc = ax.scatter(mean_tp, mean_fn, c=log_p, cmap="RdYlBu_r",
                s=12, alpha=0.65, linewidths=0, zorder=3)
cb = fig.colorbar(sc, ax=ax, shrink=0.8)
cb.set_label("−log₁₀(p_fdr)", fontsize=9)
cb.ax.tick_params(labelsize=8)

# Identity line
lim = max(mean_tp.max(), mean_fn.max()) * 1.05
ax.plot([0, lim], [0, lim], color="#888888", lw=1.0, ls="--", zorder=2)

# Label pars orbitalis if present
for f_i in range(len(feat_names)):
    if "parsorbitalis" in str(feat_names[f_i]) and "rh" in str(feat_names[f_i]):
        ax.annotate("pars orbitalis-rh",
                    xy=(mean_tp[f_i], mean_fn[f_i]),
                    xytext=(mean_tp[f_i] + lim * 0.07, mean_fn[f_i] + lim * 0.03),
                    fontsize=7.5, color="#333333",
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))
        break

ax.set_xlim(-lim * 0.02, lim)
ax.set_ylim(-lim * 0.02, lim)
ax.set_xlabel("Mean |SHAP| in TP subjects", fontsize=10, labelpad=6)
ax.set_ylabel("Mean |SHAP| in FN subjects", fontsize=10, labelpad=6)
ax.set_title("SHAP signal: TP vs FN per feature", fontsize=11,
             fontweight="semibold", pad=8)
_ax_style(ax)

fig.savefig(FIGURES_DIR / "fn_shap_scatter.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_shap_scatter.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 3 — Global deviation: are FN subjects generally less deviant?
# ══════════════════════════════════════════════════════════════════════════════
print("\nAnalysis 3: global deviation comparison …")

edi  = pd.read_csv(TINNORM_DIR / "results" / "tables" / "edi_scores.csv")
dev  = pd.read_csv(TINNORM_DIR / "results" / "tables" / "deviation_counts.csv")

outcome_map = master.set_index("subject_id")["outcome"].to_dict()
edi["outcome"]  = edi["subject_id"].map(outcome_map)
dev["outcome"]  = dev["subject_id"].map(outcome_map)

edi_tin = edi[edi["outcome"].isin(["TP", "FN"])].copy()
dev_tin = dev[dev["outcome"].isin(["TP", "FN"])].copy()

modalities    = ["power", "regional_pli", "global_pli"]
mod_labels    = ["Power", "Regional PLI", "Global PLI"]
BOX_KW = dict(width=0.4, fliersize=0, linewidth=1.1,
              boxprops=dict(alpha=0.5),
              medianprops=dict(color="white", linewidth=2.0),
              whiskerprops=dict(linewidth=1.0, alpha=0.8),
              capprops=dict(linewidth=1.0, alpha=0.8))
STRIP_KW = dict(size=2.5, alpha=0.30, jitter=0.12, linewidth=0, zorder=3)

fig, axes = plt.subplots(2, 3, figsize=(12, 7.0))
fig.subplots_adjust(hspace=0.48, wspace=0.44,
                    left=0.09, right=0.97, top=0.93, bottom=0.10)

pal = {"TP": C["TP"], "FN": C["FN"]}
order = ["TP", "FN"]

for col_i, (mod, mod_lab) in enumerate(zip(modalities, mod_labels)):
    # Row 0: EDI
    sub_e = edi_tin[edi_tin.modality == mod][["outcome", "EDI"]].dropna()
    ax_e  = axes[0, col_i]
    sns.boxplot(data=sub_e, x="outcome", y="EDI", order=order,
                palette=pal, ax=ax_e, **BOX_KW)
    sns.stripplot(data=sub_e, x="outcome", y="EDI", order=order,
                  palette=pal, ax=ax_e, **STRIP_KW)
    for xi, grp in enumerate(order):
        vals = sub_e[sub_e.outcome == grp]["EDI"].values
        if len(vals):
            ax_e.plot(xi, vals.mean(), "D", color="white",
                      markeredgecolor="#222", markersize=5.5,
                      markeredgewidth=1.1, zorder=6)
    _, p_e = mannwhitneyu(
        sub_e[sub_e.outcome == "TP"]["EDI"].dropna(),
        sub_e[sub_e.outcome == "FN"]["EDI"].dropna(),
        alternative="two-sided")
    sig_e = "**" if p_e < 0.01 else ("*" if p_e < 0.05 else f"p={p_e:.2f}")
    ax_e.set_title(f"{mod_lab}\nEDI  ({sig_e})", fontsize=9.5, pad=4)
    ax_e.set_xlabel("")
    ax_e.set_ylabel("EDI" if col_i == 0 else "", fontsize=9)
    n_tp_m = (sub_e.outcome == "TP").sum()
    n_fn_m = (sub_e.outcome == "FN").sum()
    ax_e.set_xticklabels([f"TP\n(n={n_tp_m})", f"FN\n(n={n_fn_m})"], fontsize=8.5)
    for sp in ["top", "right", "left"]:
        ax_e.spines[sp].set_visible(False)
    ax_e.spines["bottom"].set_color("#CCCCCC")
    ax_e.tick_params(left=False, length=3, labelsize=8.5)
    ax_e.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6,
                    linestyle="--", zorder=0)
    ax_e.set_axisbelow(True)

    # Row 1: n_any (number of extreme deviations)
    sub_d = dev_tin[dev_tin.modality == mod][["outcome", "n_any"]].dropna()
    ax_d  = axes[1, col_i]
    sns.boxplot(data=sub_d, x="outcome", y="n_any", order=order,
                palette=pal, ax=ax_d, **BOX_KW)
    sns.stripplot(data=sub_d, x="outcome", y="n_any", order=order,
                  palette=pal, ax=ax_d, **STRIP_KW)
    for xi, grp in enumerate(order):
        vals = sub_d[sub_d.outcome == grp]["n_any"].values
        if len(vals):
            ax_d.plot(xi, vals.mean(), "D", color="white",
                      markeredgecolor="#222", markersize=5.5,
                      markeredgewidth=1.1, zorder=6)
    _, p_d = mannwhitneyu(
        sub_d[sub_d.outcome == "TP"]["n_any"].dropna(),
        sub_d[sub_d.outcome == "FN"]["n_any"].dropna(),
        alternative="two-sided")
    sig_d = "**" if p_d < 0.01 else ("*" if p_d < 0.05 else f"p={p_d:.2f}")
    ax_d.set_title(f"Extreme deviations  ({sig_d})", fontsize=9, pad=4)
    ax_d.set_xlabel("")
    ax_d.set_ylabel("N features |Z| > 1.96" if col_i == 0 else "", fontsize=9)
    ax_d.set_xticklabels([f"TP\n(n={n_tp_m})", f"FN\n(n={n_fn_m})"], fontsize=8.5)
    for sp in ["top", "right", "left"]:
        ax_d.spines[sp].set_visible(False)
    ax_d.spines["bottom"].set_color("#CCCCCC")
    ax_d.tick_params(left=False, length=3, labelsize=8.5)
    ax_d.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6,
                    linestyle="--", zorder=0)
    ax_d.set_axisbelow(True)

fig.suptitle("Global neural deviation: FN vs TP tinnitus subjects",
             fontsize=11, fontweight="semibold", y=0.97)
fig.savefig(FIGURES_DIR / "fn_global_deviation.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_global_deviation.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 4 — Cluster analysis: is FN a coherent tinnitus subtype?
# ══════════════════════════════════════════════════════════════════════════════
print("\nAnalysis 4: cluster analysis within tinnitus …")

tin_idx   = master.index[master.y_true == 1].tolist()
tin_meta  = master.loc[tin_idx].copy().reset_index(drop=True)
shap_tin  = sv[tin_idx, :, 1]          # (268, 680) — class-1 SHAP

# Standardize then PCA
scaler    = StandardScaler()
X_scaled  = scaler.fit_transform(shap_tin)
pca       = PCA(n_components=50, random_state=42)
X_pca     = pca.fit_transform(X_scaled)
var_exp   = pca.explained_variance_ratio_.sum()
print(f"  PCA 50 components: {var_exp:.1%} variance explained")

# Silhouette scores for k=2,3,4
ks = [2, 3, 4]
sils, km_labels = {}, {}
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    lbl = km.fit_predict(X_pca)
    sil = silhouette_score(X_pca, lbl)
    sils[k] = sil
    km_labels[k] = lbl
    print(f"  k={k}: silhouette={sil:.4f}")

best_k   = max(sils, key=sils.get)
labels_k = km_labels[best_k]
tin_meta["cluster"] = labels_k
print(f"  Best k={best_k} (silhouette={sils[best_k]:.4f})")

# Figure 4a: silhouette scores
fig, ax = plt.subplots(figsize=(4.5, 3.5))
fig.subplots_adjust(left=0.18, right=0.94, top=0.90, bottom=0.16)
ax.bar(ks, [sils[k] for k in ks], color=["#AAAAAA", "#AAAAAA", "#AAAAAA"],
       zorder=3, edgecolor="none", width=0.5)
ax.bar([best_k], [sils[best_k]], color=CLUSTER_PALETTE[0], zorder=4,
       edgecolor="none", width=0.5)
ax.set_xticks(ks)
ax.set_xticklabels([f"k={k}" for k in ks], fontsize=10)
ax.set_ylabel("Silhouette score", fontsize=10, labelpad=6)
ax.set_title("K-means clustering\n(tinnitus SHAP space)", fontsize=10.5,
             fontweight="semibold", pad=6)
for k in ks:
    ax.text(k, sils[k] + 0.002, f"{sils[k]:.3f}", ha="center", va="bottom",
            fontsize=9)
_ax_style(ax)
fig.savefig(FIGURES_DIR / "fn_cluster_silhouette.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_cluster_silhouette.pdf")

# UMAP embedding
if HAVE_UMAP:
    print("  Running UMAP …")
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                         random_state=42)
    X_umap = reducer.fit_transform(X_pca)
    tin_meta["umap1"] = X_umap[:, 0]
    tin_meta["umap2"] = X_umap[:, 1]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.subplots_adjust(wspace=0.34, left=0.05, right=0.97, top=0.92, bottom=0.12)

    # Panel 1: by cluster
    ax = axes[0]
    for ci in range(best_k):
        mask = tin_meta["cluster"] == ci
        ax.scatter(X_umap[mask, 0], X_umap[mask, 1],
                   color=CLUSTER_PALETTE[ci], s=18, alpha=0.70,
                   linewidths=0, zorder=3, label=f"Cluster {ci+1}")
    ax.set_title("By cluster", fontsize=10.5, fontweight="semibold", pad=6)
    ax.legend(frameon=False, fontsize=8.5, markerscale=1.4, loc="best")

    # Panel 2: by FN/TP
    ax = axes[1]
    fn_mask = tin_meta["outcome"] == "FN"
    tp_mask = tin_meta["outcome"] == "TP"
    ax.scatter(X_umap[tp_mask, 0], X_umap[tp_mask, 1],
               color=C["TP"], s=14, alpha=0.55, linewidths=0, zorder=2, label=f"TP (n={tp_mask.sum()})")
    ax.scatter(X_umap[fn_mask, 0], X_umap[fn_mask, 1],
               color=C["FN"], s=22, alpha=0.85, linewidths=0, zorder=3, label=f"FN (n={fn_mask.sum()})")
    ax.set_title("By classification outcome", fontsize=10.5, fontweight="semibold", pad=6)
    ax.legend(frameon=False, fontsize=8.5, markerscale=1.2, loc="best")

    # Panel 3: by THI quartile
    ax = axes[2]
    thi_vals = tin_meta["THI"].dropna()
    if len(thi_vals) > 10:
        q_labels = pd.qcut(tin_meta["THI"], q=3, labels=["Low", "Mid", "High"])
        thi_palette = {"Low": "#74C476", "Mid": "#FD8D3C", "High": "#CB181D"}
        for ql, qc in thi_palette.items():
            mask_q = q_labels == ql
            if mask_q.sum() > 0:
                ax.scatter(X_umap[mask_q, 0], X_umap[mask_q, 1],
                           color=qc, s=16, alpha=0.65, linewidths=0,
                           zorder=3, label=f"THI {ql}")
        ax.set_title("By THI severity tertile", fontsize=10.5, fontweight="semibold", pad=6)
        ax.legend(frameon=False, fontsize=8.5, markerscale=1.2, loc="best")
    else:
        ax.set_title("THI: insufficient data", fontsize=10)

    for ax in axes:
        ax.set_xlabel("UMAP-1", fontsize=9, labelpad=4)
        ax.set_ylabel("UMAP-2", fontsize=9, labelpad=4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8, length=3)

    fig.suptitle(f"UMAP of tinnitus subjects (SHAP space, PCA-50 input)",
                 fontsize=11, fontweight="semibold", y=0.99)
    fig.savefig(FIGURES_DIR / "fn_cluster_umap.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  saved fn_cluster_umap.pdf")
else:
    print("  Skipping UMAP figure (umap-learn not available)")

# Figure 4c: FN% per cluster
fig, ax = plt.subplots(figsize=(5, 3.8))
fig.subplots_adjust(left=0.16, right=0.95, top=0.90, bottom=0.14)

fn_rates = []
ns       = []
for ci in range(best_k):
    mask   = tin_meta["cluster"] == ci
    n_tot  = mask.sum()
    n_fn_c = (tin_meta.loc[mask, "outcome"] == "FN").sum()
    fn_rates.append(n_fn_c / n_tot * 100)
    ns.append(n_tot)

x_pos = np.arange(best_k)
bars = ax.bar(x_pos, fn_rates, color=[CLUSTER_PALETTE[i] for i in range(best_k)],
              edgecolor="none", zorder=3, width=0.55)

# Overall FN rate reference
overall_fn_rate = n_fn / len(tin_meta) * 100
ax.axhline(overall_fn_rate, color="#444444", lw=1.3, ls="--", zorder=4,
           label=f"Overall FN rate ({overall_fn_rate:.0f}%)")

for xi, (r, n) in enumerate(zip(fn_rates, ns)):
    ax.text(xi, r + 1.0, f"{r:.0f}%\n(n={n})", ha="center", va="bottom",
            fontsize=9)

ax.set_xticks(x_pos)
ax.set_xticklabels([f"Cluster {i+1}" for i in range(best_k)], fontsize=10)
ax.set_ylabel("FN rate (%)", fontsize=10, labelpad=6)
ax.set_title("False-negative rate per tinnitus cluster", fontsize=11,
             fontweight="semibold", pad=8)
ax.legend(frameon=False, fontsize=8.5)
ax.set_ylim(0, max(fn_rates) * 1.25)
_ax_style(ax)

fig.savefig(FIGURES_DIR / "fn_cluster_fn_rate.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_cluster_fn_rate.pdf")

# Figure 4d: clinical variables per cluster
clin_vars = [
    ("THI",       "THI score"),
    ("TFI",       "TFI score"),
    ("age",       "Age (years)"),
    ("PTA4_mean", "PTA₄ mean (dB HL)"),
]

fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
fig.subplots_adjust(wspace=0.46, left=0.07, right=0.98, top=0.90, bottom=0.12)

clust_palette = {i: CLUSTER_PALETTE[i] for i in range(best_k)}

for col_i, (col, lab) in enumerate(clin_vars):
    ax = axes[col_i]
    plot_df = tin_meta[["cluster", col]].dropna().copy()
    plot_df["Cluster"] = plot_df["cluster"].apply(lambda x: f"C{int(x)+1}")
    clust_order = [f"C{i+1}" for i in range(best_k)]
    clust_pal   = {f"C{i+1}": CLUSTER_PALETTE[i] for i in range(best_k)}

    sns.boxplot(data=plot_df, x="Cluster", y=col, order=clust_order,
                palette=clust_pal, ax=ax, **BOX_KW)
    sns.stripplot(data=plot_df, x="Cluster", y=col, order=clust_order,
                  palette=clust_pal, ax=ax, **STRIP_KW)
    for xi, grp in enumerate(clust_order):
        vals = plot_df[plot_df.Cluster == grp][col].values
        if len(vals):
            ax.plot(xi, vals.mean(), "D", color="white",
                    markeredgecolor="#222", markersize=5.5,
                    markeredgewidth=1.1, zorder=6)

    ax.set_xlabel("")
    ax.set_ylabel(lab, fontsize=9, labelpad=4)
    ax.set_xticklabels(clust_order, fontsize=9)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(left=False, length=3, labelsize=8.5)
    ax.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6,
                  linestyle="--", zorder=0)
    ax.set_axisbelow(True)

fig.suptitle("Clinical profile per tinnitus cluster", fontsize=11,
             fontweight="semibold", y=0.99)
fig.savefig(FIGURES_DIR / "fn_cluster_clinical.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_cluster_clinical.pdf")

print(f"\nAll figures saved to: {FIGURES_DIR}")
