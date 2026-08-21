"""
35_fn_sensitivity_analysis.py

Sensitivity analyses for the FN tinnitus subgroup characterisation.
Primary question: is the model detecting tinnitus-specific neural changes,
or is it confounded by hearing loss (HF-PTA)?

Five figures saved to results/figures/35_sensitivity/:
  fn_confound_audit.pdf       — prob_tinnitus vs HF-PTA in controls vs tinnitus
  fn_matched_shap.pdf         — HF-PTA-matched cohort: SHAP differences persist?
  fn_pta_quartile.pdf         — FN rate and mean prob by HF-PTA quartile
  fn_partial_corr.pdf         — raw vs HF-PTA-adjusted Spearman r per top feature
  fn_ancova_discriminant.pdf  — discriminant axis ANCOVA (group + HF-PTA + age)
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
from scipy.stats import spearmanr, mannwhitneyu, t as t_dist
from scipy.spatial.distance import cdist
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
import statsmodels.stats.anova as sm_anova
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Paths ─────────────────────────────────────────────────────────────────────
TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
CLF_DIR     = TINNORM_DIR / "clfs" / "J_bands_pli_lgbm"
SHAP_DIR    = TINNORM_DIR / "results" / "tables"
FIGURES_DIR = TINNORM_DIR / "results" / "figures" / "35_sensitivity"
MATERIAL    = Path(__file__).resolve().parent.parent / "material"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Style constants ───────────────────────────────────────────────────────────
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


def _ax_style(ax):
    ax.tick_params(axis="both", labelsize=9, length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _cohens_d(a, b):
    """Cohen's d (a − b). Negative = a < b."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return 0.0
    s_pool = np.sqrt(((n_a - 1) * a.std(ddof=1)**2 + (n_b - 1) * b.std(ddof=1)**2)
                     / (n_a + n_b - 2))
    return (a.mean() - b.mean()) / s_pool if s_pool > 0 else 0.0


def _bootstrap_ci_d(a, b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    boot = [_cohens_d(rng.choice(a, len(a), replace=True),
                      rng.choice(b, len(b), replace=True))
            for _ in range(n_boot)]
    return np.percentile(boot, [2.5, 97.5])


def _partial_spearman(x, y, z):
    """Partial Spearman r_{xy.z} via the formula:
    r_xy.z = (r_xy - r_xz*r_yz) / sqrt((1-r_xz^2)(1-r_yz^2))
    Returns (partial_r, approx_p_value) using t-dist with df=n-3.
    """
    r_xy = spearmanr(x, y)[0]
    r_xz = spearmanr(x, z)[0]
    r_yz = spearmanr(y, z)[0]
    denom = np.sqrt(max(1e-10, (1 - r_xz**2) * (1 - r_yz**2)))
    pr = (r_xy - r_xz * r_yz) / denom
    pr = np.clip(pr, -1 + 1e-8, 1 - 1e-8)
    n = len(x)
    t_val = pr * np.sqrt((n - 3) / (1 - pr**2))
    p_val = 2 * t_dist.sf(abs(t_val), df=n - 3)
    return pr, p_val


def _shorten(name):
    s = str(name)
    for b, sym in [("theta", "θ"), ("alpha", "α"), ("beta", "β"),
                   ("delta", "δ"), ("gamma", "γ"), ("hgamma", "hγ")]:
        s = s.replace(f"_{b}", f" {sym}")
    s = s.replace("-rh", "-R").replace("-lh", "-L")
    return s[:38]


# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data …")
master     = pd.read_csv(MATERIAL / "master_clean.csv")
y          = np.load(CLF_DIR / "y.npy").astype(int)
y_prob     = np.load(CLF_DIR / "y_prob.npy")
y_pred     = np.load(CLF_DIR / "y_pred.npy").astype(int)
sv         = np.load(SHAP_DIR / "shap_values.npy")            # (544, 680, 2)
feat_names = np.load(SHAP_DIR / "shap_feature_names.npy", allow_pickle=True)

master["y_true"]        = y
master["y_pred"]        = y_pred
master["prob_tinnitus"] = y_prob
correct                 = master["y_true"] == master["y_pred"]
master["outcome"]       = np.where((master.y_true == 1) &  correct, "TP",
                          np.where((master.y_true == 0) &  correct, "TN",
                          np.where((master.y_true == 1) & ~correct, "FN", "FP")))

fn_idx  = master.index[master.outcome == "FN"].tolist()
tp_idx  = master.index[master.outcome == "TP"].tolist()
tn_idx  = master.index[master.outcome == "TN"].tolist()
fp_idx  = master.index[master.outcome == "FP"].tolist()
tin_idx = master.index[master.y_true == 1].tolist()

print("Outcome counts:", master["outcome"].value_counts().to_dict())

# ── PCA-50 + linear discriminant axis (identical to script 34) ────────────────
print("Computing PCA-50 and discriminant axis …")
shap1    = sv[:, :, 1]            # signed class-1 SHAP, shape (544, 680)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(shap1)
pca      = PCA(n_components=50, random_state=42)
X_pca    = pca.fit_transform(X_scaled)

tp_c  = X_pca[tp_idx].mean(axis=0)
tn_c  = X_pca[tn_idx].mean(axis=0)
axis  = tp_c - tn_c
axis /= np.linalg.norm(axis)
proj  = X_pca @ axis               # scalar per subject (all 544)
master["disc_proj"] = proj

for grp, idx in [("TP", tp_idx), ("FN", fn_idx), ("TN", tn_idx)]:
    p = proj[np.array(idx)]
    print(f"  Discriminant {grp}: mean={p.mean():.3f}, SD={p.std():.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Confound audit: prob_tinnitus vs HF-PTA in controls and tinnitus
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 1: confound audit …")

fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
fig.subplots_adjust(wspace=0.06, left=0.09, right=0.97, top=0.91, bottom=0.13)

panels = [
    (ax_c, "Controls  (n=276)", [("TN", tn_idx), ("FP", fp_idx)],
     master[master.y_true == 0]),
    (ax_t, "Tinnitus  (n=268)", [("TP", tp_idx), ("FN", fn_idx)],
     master[master.y_true == 1]),
]
for ax, title, grp_list, sub_all in panels:
    for grp, idx in grp_list:
        sub_g = master.loc[idx].dropna(subset=["PTA4_HF", "prob_tinnitus"])
        ax.scatter(sub_g["PTA4_HF"], sub_g["prob_tinnitus"],
                   color=C[grp], s=22, alpha=0.55, linewidths=0, zorder=3,
                   label=f"{grp}  (n={len(sub_g)})")

    sub_clean = sub_all.dropna(subset=["PTA4_HF", "prob_tinnitus"])
    x_all = sub_clean["PTA4_HF"].values
    y_all = sub_clean["prob_tinnitus"].values
    if len(x_all) > 10:
        m, b_lin = np.polyfit(x_all, y_all, 1)
        x_fit = np.linspace(x_all.min(), x_all.max(), 100)
        ax.plot(x_fit, m * x_fit + b_lin, color="#333333", lw=1.5, zorder=4)

    r, p = spearmanr(x_all, y_all)
    sig  = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    ax.text(0.97, 0.06, f"r = {r:.3f}  {sig}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.5, color="#222222")
    ax.axhline(0.5, color="#888888", lw=1.0, ls="--", alpha=0.7, zorder=2)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel("HF-PTA (dB HL)", fontsize=10, labelpad=5)
    ax.set_title(title, fontsize=10.5, fontweight="semibold", pad=7)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _ax_style(ax)

ax_c.set_ylabel("Predicted prob. (tinnitus)", fontsize=10, labelpad=5)
fig.suptitle("Model confound audit: does predicted tinnitus probability track hearing loss?",
             fontsize=11, fontweight="semibold", y=0.97)
fig.savefig(FIGURES_DIR / "fn_confound_audit.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)

for grp, idx in [("TN", tn_idx), ("FP", fp_idx), ("TP", tp_idx), ("FN", fn_idx)]:
    sub_g = master.loc[idx].dropna(subset=["PTA4_HF", "prob_tinnitus"])
    r, p = spearmanr(sub_g["PTA4_HF"], sub_g["prob_tinnitus"])
    print(f"  prob ~ PTA4_HF in {grp:2s}:  r={r:.3f},  p={p:.4f}")
print("  saved fn_confound_audit.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — HF-PTA-matched cohort SHAP analysis
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 2: HF-PTA matched cohort …")

fn_pta = master.loc[fn_idx, "PTA4_HF"].values.reshape(-1, 1)
tp_pta = master.loc[tp_idx, "PTA4_HF"].values.reshape(-1, 1)

# Greedy nearest-neighbor matching (FN → TP), caliper = 10 dB
CALIPER_DB = 10.0
dist_mat   = cdist(fn_pta, tp_pta, metric="euclidean")   # (85, 183)
used_tp    = set()
matched_fn, matched_tp = [], []

for fn_i in range(len(fn_idx)):
    sorted_tp = np.argsort(dist_mat[fn_i])
    for tp_j in sorted_tp:
        if tp_j not in used_tp and dist_mat[fn_i, tp_j] <= CALIPER_DB:
            matched_fn.append(fn_i)
            matched_tp.append(tp_j)
            used_tp.add(tp_j)
            break

n_pairs = len(matched_fn)
print(f"  Matched {n_pairs} FN–TP pairs  (caliper = {CALIPER_DB} dB)")

fn_match_global = [fn_idx[i] for i in matched_fn]
tp_match_global = [tp_idx[j] for j in matched_tp]

fn_m_pta = master.loc[fn_match_global, "PTA4_HF"].values
tp_m_pta = master.loc[tp_match_global, "PTA4_HF"].values
print(f"  Matched FN HF-PTA: {fn_m_pta.mean():.1f} ± {fn_m_pta.std():.1f} dB")
print(f"  Matched TP HF-PTA: {tp_m_pta.mean():.1f} ± {tp_m_pta.std():.1f} dB")

# Top 10 features by |mean signed SHAP difference| (TP − FN), full cohort
mean_tp_s = shap1[tp_idx].mean(axis=0)
mean_fn_s = shap1[fn_idx].mean(axis=0)
top10_idx = np.argsort(np.abs(mean_tp_s - mean_fn_s))[::-1][:10]
top10_names = [_shorten(feat_names[i]) for i in top10_idx]

# Cohen's d — unmatched vs matched
ds_u, cis_u, ds_m, cis_m = [], [], [], []
for fi in top10_idx:
    a_u, b_u = shap1[fn_idx, fi], shap1[tp_idx, fi]
    a_m, b_m = shap1[fn_match_global, fi], shap1[tp_match_global, fi]
    ds_u.append(_cohens_d(a_u, b_u));   cis_u.append(_bootstrap_ci_d(a_u, b_u))
    ds_m.append(_cohens_d(a_m, b_m));   cis_m.append(_bootstrap_ci_d(a_m, b_m, seed=99))

fig, (ax_f, ax_v) = plt.subplots(2, 1, figsize=(9, 10.0),
                                  gridspec_kw={"height_ratios": [1.8, 1]})
fig.subplots_adjust(hspace=0.50, left=0.38, right=0.95, top=0.95, bottom=0.06)

# Panel A — paired forest (unmatched filled, matched open)
y_pos  = np.arange(10)
offset = 0.17
for i, (d_u, ci_u, d_m, ci_m) in enumerate(zip(ds_u, cis_u, ds_m, cis_m)):
    ax_f.errorbar(d_u, i - offset,
                  xerr=[[d_u - ci_u[0]], [ci_u[1] - d_u]],
                  fmt="o", color=C["FN"], ecolor=C["FN"], elinewidth=1.3,
                  capsize=3.5, capthick=1.3, markersize=6.5, zorder=4,
                  label="Unmatched (n=85 vs 183)" if i == 0 else "")
    ax_f.errorbar(d_m, i + offset,
                  xerr=[[d_m - ci_m[0]], [ci_m[1] - d_m]],
                  fmt="o", color=C["FN"], ecolor=C["FN"], elinewidth=1.3,
                  capsize=3.5, capthick=1.3, markersize=6.5, alpha=0.45,
                  mfc="white", mec=C["FN"], mew=1.5, zorder=4,
                  label=f"HF-PTA matched (n={n_pairs} pairs)" if i == 0 else "")

ax_f.axvline(0, color="#444444", lw=1.2, ls="--", zorder=3)
ax_f.set_yticks(y_pos)
ax_f.set_yticklabels(top10_names, fontsize=8.5)
ax_f.invert_yaxis()
ax_f.set_xlabel("Cohen's d   (FN − TP)   signed SHAP", fontsize=9.5, labelpad=6)
ax_f.set_title(f"SHAP differences FN vs TP: full cohort vs HF-PTA-matched pairs\n"
               f"Matched {n_pairs} pairs at caliper {CALIPER_DB} dB — "
               f"do differences survive hearing control?",
               fontsize=9.5, fontweight="semibold", pad=8)
ax_f.legend(frameon=False, fontsize=8.5, loc="lower right")
for sp in ["top", "right", "left"]:
    ax_f.spines[sp].set_visible(False)
ax_f.spines["bottom"].set_color("#CCCCCC")
ax_f.tick_params(left=False, length=3, labelsize=8.5)
ax_f.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6, linestyle="--", zorder=0)
ax_f.set_axisbelow(True)

# Panel B — pars orbitalis theta violin in matched cohort
THETA_I = 399
fn_theta_m = shap1[fn_match_global, THETA_I]
tp_theta_m = shap1[tp_match_global, THETA_I]
_, p_theta = mannwhitneyu(fn_theta_m, tp_theta_m, alternative="two-sided")
d_theta_m  = _cohens_d(fn_theta_m, tp_theta_m)

df_v = pd.DataFrame({
    "SHAP":  np.concatenate([tp_theta_m, fn_theta_m]),
    "group": ["TP"] * len(tp_theta_m) + ["FN"] * len(fn_theta_m),
})
pal_v = {"TP": C["TP"], "FN": C["FN"]}
sns.boxplot(data=df_v, x="group", y="SHAP", order=["TP", "FN"],
            palette=pal_v, ax=ax_v, **BOX_KW)
sns.stripplot(data=df_v, x="group", y="SHAP", order=["TP", "FN"],
              palette=pal_v, ax=ax_v, **STRIP_KW)
for xi, (grp, vals) in enumerate([("TP", tp_theta_m), ("FN", fn_theta_m)]):
    ax_v.plot(xi, vals.mean(), "D", color="white",
              markeredgecolor="#222", markersize=6, markeredgewidth=1.2, zorder=6)
    ax_v.text(xi, vals.mean() + 0.35, f"{vals.mean():.2f}",
              ha="center", va="bottom", fontsize=9, color=C[grp])
ax_v.axhline(0, color="#555555", lw=1.0, ls="--", alpha=0.7, zorder=2)
sig_str = ("***" if p_theta < 0.001 else "**" if p_theta < 0.01 else
           "*" if p_theta < 0.05 else "ns")
ax_v.set_title(f"Pars orbitalis-R  θ  signed SHAP  —  matched cohort  (n={n_pairs} pairs)\n"
               f"Cohen's d = {d_theta_m:.3f}   MWU {sig_str}",
               fontsize=9.5, fontweight="semibold", pad=6)
ax_v.set_xticklabels([f"TP\n(n={len(tp_theta_m)})", f"FN\n(n={len(fn_theta_m)})"],
                     fontsize=9.5)
ax_v.set_xlabel("")
ax_v.set_ylabel("Signed SHAP  (tinnitus class)", fontsize=9, labelpad=4)
for sp in ["top", "right", "left"]:
    ax_v.spines[sp].set_visible(False)
ax_v.spines["bottom"].set_color("#CCCCCC")
ax_v.tick_params(left=False, length=3, labelsize=9)
ax_v.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6, linestyle="--", zorder=0)
ax_v.set_axisbelow(True)

fig.savefig(FIGURES_DIR / "fn_matched_shap.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Matched theta SHAP: FN={fn_theta_m.mean():.3f}, "
      f"TP={tp_theta_m.mean():.3f}, d={d_theta_m:.3f}, p={p_theta:.4f}")
print("  saved fn_matched_shap.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — FN rate stratified by HF-PTA quartile
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 3: FN rate by HF-PTA quartile …")

tin = master[master.y_true == 1].copy().reset_index(drop=True)
_, bins = pd.qcut(tin["PTA4_HF"], q=4, retbins=True, labels=False)
tin["quartile"] = pd.qcut(tin["PTA4_HF"], q=4, labels=False)

q_labels    = [f"Q{i+1}\n{bins[i]:.0f}–{bins[i+1]:.0f} dB" for i in range(4)]
fn_counts   = []
tp_counts   = []
fn_rates    = []
mean_probs  = []
for qi in range(4):
    mask   = tin["quartile"] == qi
    n_fn_q = int((mask & (tin["outcome"] == "FN")).sum())
    n_tp_q = int((mask & (tin["outcome"] == "TP")).sum())
    fn_counts.append(n_fn_q)
    tp_counts.append(n_tp_q)
    total_q = n_fn_q + n_tp_q
    fn_rates.append(n_fn_q / total_q * 100 if total_q > 0 else 0.0)
    mean_probs.append(tin.loc[mask, "prob_tinnitus"].mean())
    print(f"  Q{qi+1}: TP={n_tp_q}, FN={n_fn_q}, FN%={fn_rates[-1]:.0f}%, "
          f"mean_prob={mean_probs[-1]:.3f}")

fig, ax1 = plt.subplots(figsize=(8, 5.2))
fig.subplots_adjust(left=0.12, right=0.87, top=0.90, bottom=0.14)

x_pos = np.arange(4)
ax1.bar(x_pos, tp_counts, color=C["TP"], alpha=0.80, edgecolor="none",
        zorder=3, width=0.55, label="TP (detected)")
ax1.bar(x_pos, fn_counts, bottom=tp_counts, color=C["FN"], alpha=0.80,
        edgecolor="none", zorder=3, width=0.55, label="FN (missed)")

for xi in range(4):
    total = tp_counts[xi] + fn_counts[xi]
    ax1.text(xi, total + 1.5, f"{fn_rates[xi]:.0f}%",
             ha="center", va="bottom", fontsize=10.5,
             fontweight="semibold", color=C["FN"])

ax1.set_xticks(x_pos)
ax1.set_xticklabels(q_labels, fontsize=9.5)
ax1.set_xlabel("HF-PTA quartile", fontsize=10, labelpad=5)
ax1.set_ylabel("Number of tinnitus subjects", fontsize=10, labelpad=5)
ax1.legend(frameon=False, fontsize=9, loc="upper left")
_ax_style(ax1)

ax2 = ax1.twinx()
ax2.plot(x_pos, mean_probs, "o-", color="#333333", lw=1.9,
         markersize=8.5, zorder=5, label="Mean pred. prob.")
ax2.set_ylabel("Mean predicted probability (tinnitus)", fontsize=9.5,
               labelpad=5, color="#333333")
ax2.set_ylim(0, 1.1)
ax2.tick_params(labelsize=9, length=3, colors="#333333")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color("#CCCCCC")
ax2.legend(frameon=False, fontsize=9, loc="upper right")

ax1.set_title("Classification outcome and predicted probability by HF-PTA quartile\n"
              "(tinnitus subjects only, n=268; FN% annotated in red)",
              fontsize=10.5, fontweight="semibold", pad=8)
fig.savefig(FIGURES_DIR / "fn_pta_quartile.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_pta_quartile.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Partial Spearman r: raw vs HF-PTA-adjusted
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 4: partial correlation (raw vs HF-PTA-adjusted) …")

tin_clean = master.loc[tin_idx].dropna(subset=["PTA4_HF"]).copy()
tin_rows  = tin_clean.index.tolist()
outcome_bin = (tin_clean["outcome"] == "TP").astype(float).values
hfpta_vals  = tin_clean["PTA4_HF"].values

# Rank top 20 features by |mean TP SHAP − mean FN SHAP|
top20_idx   = np.argsort(np.abs(mean_tp_s - mean_fn_s))[::-1][:20]
top20_names = [_shorten(feat_names[i]) for i in top20_idx]

raw_r_list, raw_p_list, adj_r_list, adj_p_list = [], [], [], []
for fi in top20_idx:
    feat_vals = shap1[tin_rows, fi]
    r_raw, p_raw = spearmanr(feat_vals, outcome_bin)
    r_adj, p_adj = _partial_spearman(feat_vals, outcome_bin, hfpta_vals)
    raw_r_list.append(r_raw);   raw_p_list.append(p_raw)
    adj_r_list.append(r_adj);   adj_p_list.append(p_adj)

_, raw_fdr, _, _ = multipletests(raw_p_list, method="fdr_bh")
_, adj_fdr, _, _ = multipletests(adj_p_list, method="fdr_bh")

fig, ax = plt.subplots(figsize=(8.5, 7.5))
fig.subplots_adjust(left=0.38, right=0.95, top=0.92, bottom=0.10)

y_pos  = np.arange(20)
offset = 0.18
for i in range(20):
    col_r = C["TP"]    if raw_fdr[i] < 0.05 else "#AAAAAA"
    col_a = "#D94F00"  if adj_fdr[i] < 0.05 else "#AAAAAA"
    # Connector
    ax.plot([raw_r_list[i], adj_r_list[i]],
            [i - offset, i + offset],
            color="#DDDDDD", lw=1.0, zorder=2)
    # Raw (filled)
    ax.plot(raw_r_list[i], i - offset, "o", color=col_r,
            markersize=7, zorder=4,
            label="Raw Spearman r" if i == 0 else "")
    # Adjusted (open)
    ax.plot(adj_r_list[i], i + offset, "o", color=col_a,
            markersize=7, zorder=4, mfc="white", mec=col_a, mew=1.6,
            label="Partial r  (adj. HF-PTA)" if i == 0 else "")

ax.axvline(0, color="#444444", lw=1.2, ls="--", zorder=3)
ax.set_yticks(y_pos)
ax.set_yticklabels(top20_names, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Spearman r with classification outcome  (FN = 0, TP = 1)",
              fontsize=9.5, labelpad=6)
ax.set_title("Top-20 feature SHAP correlates: raw vs HF-PTA-adjusted\n"
             "Filled = FDR-significant; Open = HF-PTA-adjusted partial r",
             fontsize=9.5, fontweight="semibold", pad=8)

handles = [
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C["TP"],
               markersize=8, label=f"Raw r, FDR-sig.  ({(raw_fdr<0.05).sum()}/20)"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#AAAAAA",
               markersize=8, label="Raw r, ns"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor="#D94F00", markeredgewidth=1.6,
               markersize=8, label=f"Partial r adj. HF-PTA, FDR-sig.  ({(adj_fdr<0.05).sum()}/20)"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
               markeredgecolor="#AAAAAA", markeredgewidth=1.6,
               markersize=8, label="Partial r adj. HF-PTA, ns"),
]
ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower right")
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(left=False, length=3, labelsize=8.5)
ax.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6, linestyle="--", zorder=0)
ax.set_axisbelow(True)

fig.savefig(FIGURES_DIR / "fn_partial_corr.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"  Raw FDR-sig: {(raw_fdr<0.05).sum()}/20;  "
      f"Partial-r FDR-sig after HF-PTA control: {(adj_fdr<0.05).sum()}/20")
print("  saved fn_partial_corr.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Discriminant axis ANCOVA (group + HF-PTA + age)
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 5: ANCOVA on discriminant axis …")

tin_anc = master.loc[tin_idx].dropna(subset=["PTA4_HF", "age"]).copy()
tin_anc["group_bin"] = (tin_anc["outcome"] == "TP").astype(float)

model   = smf.ols("disc_proj ~ group_bin + PTA4_HF + age", data=tin_anc).fit()
print(model.summary().as_text())

group_beta = model.params["group_bin"]
group_t    = model.tvalues["group_bin"]
group_p    = model.pvalues["group_bin"]

anova_tab  = sm_anova.anova_lm(model, typ=1)
ss_group   = anova_tab.loc["group_bin", "sum_sq"]
ss_resid   = anova_tab.loc["Residual",  "sum_sq"]
eta2_p     = ss_group / (ss_group + ss_resid)
print(f"\n  ANCOVA group: β={group_beta:.3f}, t={group_t:.3f}, "
      f"p={group_p:.4f}, partial η² = {eta2_p:.4f}")

fig, ax = plt.subplots(figsize=(8, 5.5))
fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.13)

for grp in ["FN", "TP"]:
    sub = tin_anc[tin_anc["outcome"] == grp]
    ax.scatter(sub["PTA4_HF"], sub["disc_proj"],
               color=C[grp], s=22, alpha=0.55, linewidths=0, zorder=3,
               label=f"{grp}  (n={len(sub)})")
    if len(sub) > 5:
        m, b_lin = np.polyfit(sub["PTA4_HF"].values, sub["disc_proj"].values, 1)
        x_fit = np.linspace(sub["PTA4_HF"].min(), sub["PTA4_HF"].max(), 100)
        ax.plot(x_fit, m * x_fit + b_lin, color=C[grp], lw=2.0, alpha=0.8, zorder=4)

sig_str = ("***" if group_p < 0.001 else "**" if group_p < 0.01 else
           "*" if group_p < 0.05 else "ns")
annot = (f"ANCOVA  (controlling for HF-PTA + age):\n"
         f"β_group = {group_beta:.3f},   t = {group_t:.2f},   "
         f"p = {group_p:.4f}  {sig_str}\n"
         f"partial η² = {eta2_p:.4f}")
ax.text(0.97, 0.97, annot, transform=ax.transAxes,
        ha="right", va="top", fontsize=8.5, color="#222222",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  edgecolor="#CCCCCC", alpha=0.92))

ax.axhline(0, color="#888888", lw=0.8, ls="--", alpha=0.6, zorder=2)
ax.set_xlabel("HF-PTA (dB HL)", fontsize=10, labelpad=5)
ax.set_ylabel("Discriminant axis projection\n(control ← → tinnitus)", fontsize=10, labelpad=5)
ax.set_title("Discriminant axis projection vs HF-PTA\n"
             "(tinnitus subjects only; regression lines per classification outcome)",
             fontsize=10.5, fontweight="semibold", pad=8)
ax.legend(frameon=False, fontsize=9, loc="upper left")
_ax_style(ax)

fig.savefig(FIGURES_DIR / "fn_ancova_discriminant.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_ancova_discriminant.pdf")

# ── Final summary ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("SENSITIVITY ANALYSIS SUMMARY")
print(f"{'='*60}")
print(f"Figure 1  — Confound audit: prob ~ HF-PTA within each group")
print(f"Figure 2  — Matched cohort: {n_pairs} FN–TP pairs at {CALIPER_DB} dB caliper")
print(f"             Pars orbitalis theta: FN={fn_theta_m.mean():.3f}, "
      f"TP={tp_theta_m.mean():.3f}, d={d_theta_m:.3f}, p={p_theta:.4f}")
print(f"Figure 3  — FN rates by HF-PTA quartile: "
      + "  ".join([f"Q{i+1}={fn_rates[i]:.0f}%" for i in range(4)]))
print(f"Figure 4  — Partial r after HF-PTA: {(adj_fdr<0.05).sum()}/20 features remain sig.")
print(f"Figure 5  — ANCOVA group effect: β={group_beta:.3f}, p={group_p:.4f}, η²={eta2_p:.4f}")
print(f"\nAll figures saved to: {FIGURES_DIR}")
