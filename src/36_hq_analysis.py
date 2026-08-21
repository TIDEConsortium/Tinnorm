"""
36_hq_analysis.py

Hyperacusis analysis for the FN tinnitus subgroup.
Question: do FN subjects (better HF-PTA) also have hyperacusis,
consistent with a tinnitus+hyperacusis subtype?

Zurich excluded: different HQ protocol (no pre-computed total score).

Five figures saved to results/figures/36_hyperacusis/:
  hq_group_comparison.pdf     — HQ score by outcome group
  hq_vs_pta_scatter.pdf       — HQ score vs HF-PTA (tinnitus subjects)
  fn_rate_by_hq_quartile.pdf  — FN rate and mean prob by HQ quartile
  hq_partial_corr.pdf         — partial correlations: FN ~ HQ controlling for HF-PTA
  hq_vs_disc_proj.pdf         — HQ score vs discriminant axis projection
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, mannwhitneyu, t as t_dist
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ── Paths ─────────────────────────────────────────────────────────────────────
TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
CLF_DIR     = TINNORM_DIR / "clfs" / "J_bands_pli_lgbm"
SHAP_DIR    = TINNORM_DIR / "results" / "tables"
FIGURES_DIR = TINNORM_DIR / "results" / "figures" / "36_hyperacusis"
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
    """Partial Spearman r_{xy.z} controlling for z.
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


def _sig_str(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# ── Load classifier outputs ───────────────────────────────────────────────────
print("Loading data …")
master     = pd.read_csv(MATERIAL / "master_clean.csv")
y          = np.load(CLF_DIR / "y.npy").astype(int)
y_prob     = np.load(CLF_DIR / "y_prob.npy")
y_pred     = np.load(CLF_DIR / "y_pred.npy").astype(int)
sv         = np.load(SHAP_DIR / "shap_values.npy")   # (544, 680, 2)

master["y_true"]        = y
master["y_pred"]        = y_pred
master["prob_tinnitus"] = y_prob
correct                 = master["y_true"] == master["y_pred"]
master["outcome"]       = np.where((master.y_true == 1) &  correct, "TP",
                          np.where((master.y_true == 0) &  correct, "TN",
                          np.where((master.y_true == 1) & ~correct, "FN", "FP")))

# ── Load HQ data and merge ────────────────────────────────────────────────────
print("Loading HQ data from Aggregated XLSX …")
df_hq_raw = pd.read_excel(
    MATERIAL / "Aggregated_Questionnaire_TIDE_Final_260326.xlsx",
    sheet_name="Questionnaire_data_TIDE_ALL",
    usecols=["study_id", "HQ_SCORE"],
)
df_hq_raw["subject_id"] = df_hq_raw["study_id"].astype(str)
master["subject_id"]    = master["subject_id"].astype(str)
master = master.merge(df_hq_raw[["subject_id", "HQ_SCORE"]], on="subject_id", how="left")
master.rename(columns={"HQ_SCORE": "hq_score"}, inplace=True)

print(f"  HQ missing overall: {master['hq_score'].isna().sum()}/{len(master)}")
print("  HQ missing by site:")
for site, grp in master.groupby("site"):
    n_miss = grp["hq_score"].isna().sum()
    print(f"    {site:12s}: {n_miss}/{len(grp)} missing")

# ── PCA-50 + discriminant axis (all 544, same as scripts 34/35) ───────────────
print("\nComputing PCA-50 and discriminant axis …")
shap1    = sv[:, :, 1]
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(shap1)
pca      = PCA(n_components=50, random_state=42)
X_pca    = pca.fit_transform(X_scaled)

tp_idx_all = master.index[master.outcome == "TP"].tolist()
tn_idx_all = master.index[master.outcome == "TN"].tolist()

tp_c  = X_pca[tp_idx_all].mean(axis=0)
tn_c  = X_pca[tn_idx_all].mean(axis=0)
axis  = tp_c - tn_c
axis /= np.linalg.norm(axis)
proj  = X_pca @ axis
master["disc_proj"] = proj

print("Outcome counts (all sites):", master["outcome"].value_counts().to_dict())

# ── Primary analysis subset: non-Zurich, non-null HQ ────────────────────────
df_nozue = master[master["site"] != "zuerich"].copy()
n_before = len(df_nozue)
df_nozue = df_nozue.dropna(subset=["hq_score"]).reset_index(drop=True)
print(f"\nNon-Zurich: {n_before} → {len(df_nozue)} after HQ filter")
print("Outcome counts (non-Zurich, HQ complete):")
print(df_nozue["outcome"].value_counts().to_dict())
print("\nHQ score by group (mean ± SD):")
for grp in ["TP", "FN", "TN", "FP"]:
    sub = df_nozue[df_nozue["outcome"] == grp]["hq_score"]
    if len(sub) > 0:
        print(f"  {grp}: n={len(sub)},  {sub.mean():.2f} ± {sub.std():.2f}")

nz_fn  = df_nozue[df_nozue.outcome == "FN"]
nz_tp  = df_nozue[df_nozue.outcome == "TP"]
nz_tn  = df_nozue[df_nozue.outcome == "TN"]
nz_fp  = df_nozue[df_nozue.outcome == "FP"]
nz_tin = df_nozue[df_nozue.y_true == 1]


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — HQ score by outcome group
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 1: HQ score by outcome group …")

pairs     = [("FN", "TP"), ("FN", "TN"), ("TP", "TN")]
mwu_p, mwu_d, mwu_ci = [], [], []
for g1, g2 in pairs:
    a = df_nozue[df_nozue.outcome == g1]["hq_score"].values
    b = df_nozue[df_nozue.outcome == g2]["hq_score"].values
    _, p = mannwhitneyu(a, b, alternative="two-sided")
    d    = _cohens_d(a, b)
    ci   = _bootstrap_ci_d(a, b)
    mwu_p.append(p);  mwu_d.append(d);  mwu_ci.append(ci)
    print(f"  {g1} vs {g2}: d={d:.3f} [{ci[0]:.3f}, {ci[1]:.3f}],  p={p:.4f}")

_, mwu_fdr, _, _ = multipletests(mwu_p, method="fdr_bh")
for (g1, g2), p_fdr in zip(pairs, mwu_fdr):
    print(f"  {g1} vs {g2}: FDR p={p_fdr:.4f}")

order      = ["TP", "FN", "TN", "FP"]
n_by_grp   = {g: len(df_nozue[df_nozue.outcome == g]) for g in order}
df_plot    = df_nozue[df_nozue.outcome.isin(order)].copy()
pal        = {g: C[g] for g in order}

fig, ax = plt.subplots(figsize=(7.5, 5.5))
fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.13)

sns.boxplot(data=df_plot, x="outcome", y="hq_score", order=order, palette=pal, ax=ax, **BOX_KW)
sns.stripplot(data=df_plot, x="outcome", y="hq_score", order=order, palette=pal, ax=ax, **STRIP_KW)

for xi, grp in enumerate(order):
    vals = df_nozue[df_nozue.outcome == grp]["hq_score"].values
    if len(vals) > 0:
        ax.plot(xi, vals.mean(), "D", color="white",
                markeredgecolor="#222", markersize=6, markeredgewidth=1.2, zorder=6)
        ax.text(xi, vals.mean() + 0.9, f"{vals.mean():.1f}",
                ha="center", va="bottom", fontsize=9, color=C[grp])

d_fn_tp  = mwu_d[0];  ci_fn_tp = mwu_ci[0]
ax.text(0.50, 0.98,
        f"FN vs TP: d = {d_fn_tp:.2f} [{ci_fn_tp[0]:.2f}, {ci_fn_tp[1]:.2f}]   "
        f"FDR {_sig_str(mwu_fdr[0])}",
        transform=ax.transAxes, ha="center", va="top", fontsize=9, color=C["FN"])

ax.set_xticklabels([f"{g}\n(n={n_by_grp.get(g, 0)})" for g in order], fontsize=9.5)
ax.set_xlabel("")
ax.set_ylabel("Hyperacusis Questionnaire (HQ) score", fontsize=10, labelpad=5)
ax.set_title("HQ score by classification outcome  (non-Zurich sites, HQ complete)",
             fontsize=10.5, fontweight="semibold", pad=8)
_ax_style(ax)

fig.savefig(FIGURES_DIR / "hq_group_comparison.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved hq_group_comparison.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — HQ score vs HF-PTA scatter (tinnitus subjects)
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 2: HQ vs HF-PTA scatter …")

fig, ax = plt.subplots(figsize=(8, 6))
fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.13)

for grp in ["TP", "FN"]:
    sub = nz_tin[nz_tin.outcome == grp].dropna(subset=["PTA4_HF", "hq_score"])
    ax.scatter(sub["PTA4_HF"], sub["hq_score"],
               color=C[grp], s=25, alpha=0.55, linewidths=0, zorder=3,
               label=f"{grp}  (n={len(sub)})")
    if len(sub) > 5:
        m, b_lin = np.polyfit(sub["PTA4_HF"].values, sub["hq_score"].values, 1)
        x_fit = np.linspace(sub["PTA4_HF"].min(), sub["PTA4_HF"].max(), 100)
        ax.plot(x_fit, m * x_fit + b_lin, color=C[grp], lw=2.0, alpha=0.8, zorder=4)
    r, p = spearmanr(sub["PTA4_HF"].values, sub["hq_score"].values)
    print(f"  {grp}: r(HQ~HF-PTA) = {r:.3f},  p={p:.4f}  {_sig_str(p)}")

# Overall tinnitus trend
tin_clean = nz_tin.dropna(subset=["PTA4_HF", "hq_score"])
r_all, p_all = spearmanr(tin_clean["PTA4_HF"], tin_clean["hq_score"])
print(f"  All tinnitus: r(HQ~HF-PTA) = {r_all:.3f},  p={p_all:.4f}  {_sig_str(p_all)}")
ax.text(0.97, 0.05, f"All tinnitus: r = {r_all:.3f}  {_sig_str(p_all)}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9)

ax.set_xlabel("HF-PTA (dB HL)", fontsize=10, labelpad=5)
ax.set_ylabel("HQ score", fontsize=10, labelpad=5)
ax.set_title("HQ score vs HF-PTA  (tinnitus subjects, non-Zurich)\n"
             "FN = red, TP = blue; regression lines per group",
             fontsize=10.5, fontweight="semibold", pad=8)
ax.legend(frameon=False, fontsize=9, loc="upper right")
_ax_style(ax)

fig.savefig(FIGURES_DIR / "hq_vs_pta_scatter.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved hq_vs_pta_scatter.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — FN rate by HQ score quartile
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 3: FN rate by HQ quartile …")

nz_tin_q = nz_tin.dropna(subset=["hq_score"]).copy()
_, bins_hq = pd.qcut(nz_tin_q["hq_score"], q=4, retbins=True, labels=False,
                     duplicates="drop")
nz_tin_q["hq_quartile"] = pd.qcut(nz_tin_q["hq_score"], q=4, labels=False,
                                   duplicates="drop")
n_q = nz_tin_q["hq_quartile"].nunique()

q_labels   = [f"Q{i+1}\n{bins_hq[i]:.0f}–{bins_hq[i+1]:.0f}" for i in range(n_q)]
fn_counts  = []
tp_counts  = []
fn_rates   = []
mean_probs = []
for qi in range(n_q):
    mask   = nz_tin_q["hq_quartile"] == qi
    n_fn_q = int((mask & (nz_tin_q["outcome"] == "FN")).sum())
    n_tp_q = int((mask & (nz_tin_q["outcome"] == "TP")).sum())
    fn_counts.append(n_fn_q)
    tp_counts.append(n_tp_q)
    total_q = n_fn_q + n_tp_q
    fn_rates.append(n_fn_q / total_q * 100 if total_q > 0 else 0.0)
    mean_probs.append(nz_tin_q.loc[mask, "prob_tinnitus"].mean())
    print(f"  Q{qi+1}: TP={n_tp_q}, FN={n_fn_q}, FN%={fn_rates[-1]:.0f}%, "
          f"mean_prob={mean_probs[-1]:.3f}")

fig, ax1 = plt.subplots(figsize=(8, 5.2))
fig.subplots_adjust(left=0.12, right=0.87, top=0.90, bottom=0.14)

x_pos = np.arange(n_q)
ax1.bar(x_pos, tp_counts, color=C["TP"], alpha=0.80, edgecolor="none",
        zorder=3, width=0.55, label="TP (detected)")
ax1.bar(x_pos, fn_counts, bottom=tp_counts, color=C["FN"], alpha=0.80,
        edgecolor="none", zorder=3, width=0.55, label="FN (missed)")

for xi in range(n_q):
    total = tp_counts[xi] + fn_counts[xi]
    ax1.text(xi, total + 0.8, f"{fn_rates[xi]:.0f}%",
             ha="center", va="bottom", fontsize=10.5,
             fontweight="semibold", color=C["FN"])

ax1.set_xticks(x_pos)
ax1.set_xticklabels(q_labels, fontsize=9.5)
ax1.set_xlabel("HQ score quartile", fontsize=10, labelpad=5)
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

ax1.set_title("Classification outcome by HQ score quartile  (tinnitus, non-Zurich)\n"
              "FN% annotated in red; secondary axis: mean predicted probability",
              fontsize=10.5, fontweight="semibold", pad=8)
fig.savefig(FIGURES_DIR / "fn_rate_by_hq_quartile.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved fn_rate_by_hq_quartile.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Partial correlations: FN ~ HQ controlling for HF-PTA
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 4: partial correlations …")

nz_tin_pc   = nz_tin.dropna(subset=["hq_score", "PTA4_HF"]).copy()
outcome_bin = (nz_tin_pc["outcome"] == "TP").astype(float).values
hq_vals     = nz_tin_pc["hq_score"].values
hfpta_vals  = nz_tin_pc["PTA4_HF"].values

r_hq_raw,  p_hq_raw  = spearmanr(hq_vals,    outcome_bin)
r_pta_raw, p_pta_raw = spearmanr(hfpta_vals,  outcome_bin)
r_hq_adj,  p_hq_adj  = _partial_spearman(hq_vals,   outcome_bin, hfpta_vals)
r_pta_adj, p_pta_adj = _partial_spearman(hfpta_vals, outcome_bin, hq_vals)

print(f"  Raw:     HQ r={r_hq_raw:.3f} p={p_hq_raw:.4f}  {_sig_str(p_hq_raw)};  "
      f"HF-PTA r={r_pta_raw:.3f} p={p_pta_raw:.4f}  {_sig_str(p_pta_raw)}")
print(f"  Partial: HQ|HF-PTA r={r_hq_adj:.3f} p={p_hq_adj:.4f}  {_sig_str(p_hq_adj)};  "
      f"HF-PTA|HQ r={r_pta_adj:.3f} p={p_pta_adj:.4f}  {_sig_str(p_pta_adj)}")

labels   = ["HQ score  (raw)", "HF-PTA  (raw)",
            "HQ score  (adj. for HF-PTA)", "HF-PTA  (adj. for HQ score)"]
r_vals   = [r_hq_raw, r_pta_raw, r_hq_adj,  r_pta_adj]
p_vals   = [p_hq_raw, p_pta_raw, p_hq_adj,  p_pta_adj]
filled   = [True,     True,       False,      False]
row_cols = [C["FN"],  C["TP"],    C["FN"],    C["TP"]]

fig, ax = plt.subplots(figsize=(8.5, 4.2))
fig.subplots_adjust(left=0.38, right=0.95, top=0.88, bottom=0.16)

for i, (lbl, rv, pv, fl, col) in enumerate(zip(labels, r_vals, p_vals, filled, row_cols)):
    marker_color = col if pv < 0.05 else "#AAAAAA"
    if fl:
        ax.plot(rv, i, "o", color=marker_color, markersize=9, zorder=4)
    else:
        ax.plot(rv, i, "o", color=marker_color, markersize=9, zorder=4,
                mfc="white", mec=marker_color, mew=2.0)
    offset_x = 0.012 if rv >= 0 else -0.012
    ax.text(rv + offset_x, i, f"r = {rv:.2f}  {_sig_str(pv)}",
            va="center", ha="left" if rv >= 0 else "right",
            fontsize=8.5, color=marker_color)

ax.axvline(0, color="#444444", lw=1.2, ls="--", zorder=3)
ax.set_yticks(range(4))
ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("Spearman r with classification outcome  (FN = 0, TP = 1)",
              fontsize=9.5, labelpad=6)
ax.set_title("Partial correlations: HQ and HF-PTA as independent predictors of FN status\n"
             "Filled = raw Spearman r;  Open = partial r;  non-Zurich tinnitus",
             fontsize=9.5, fontweight="semibold", pad=8)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(left=False, length=3, labelsize=9)
ax.yaxis.grid(True, alpha=0.12, color="#CCC", linewidth=0.6, linestyle="--", zorder=0)
ax.set_axisbelow(True)

fig.savefig(FIGURES_DIR / "hq_partial_corr.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved hq_partial_corr.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — HQ score vs discriminant axis projection
# ══════════════════════════════════════════════════════════════════════════════
print("\nFigure 5: HQ vs discriminant projection …")

nz_tin_disc = nz_tin.dropna(subset=["hq_score"]).copy()
r_disc, p_disc = spearmanr(nz_tin_disc["hq_score"], nz_tin_disc["disc_proj"])
print(f"  HQ vs disc_proj (tinnitus, non-Zurich): r={r_disc:.3f}, "
      f"p={p_disc:.4f}  {_sig_str(p_disc)}")

fig, ax = plt.subplots(figsize=(8, 5.5))
fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.13)

for grp in ["TP", "FN"]:
    sub = nz_tin_disc[nz_tin_disc.outcome == grp]
    ax.scatter(sub["hq_score"], sub["disc_proj"],
               color=C[grp], s=22, alpha=0.55, linewidths=0, zorder=3,
               label=f"{grp}  (n={len(sub)})")

if len(nz_tin_disc) > 5:
    m, b_lin = np.polyfit(nz_tin_disc["hq_score"].values,
                          nz_tin_disc["disc_proj"].values, 1)
    x_fit = np.linspace(nz_tin_disc["hq_score"].min(),
                        nz_tin_disc["hq_score"].max(), 100)
    ax.plot(x_fit, m * x_fit + b_lin, color="#333333", lw=1.8, alpha=0.8,
            zorder=4, label="OLS trend (all tinnitus)")

ax.text(0.97, 0.05, f"r = {r_disc:.3f}  {_sig_str(p_disc)}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5)
ax.axhline(0, color="#888888", lw=0.8, ls="--", alpha=0.6, zorder=2)
ax.set_xlabel("HQ score", fontsize=10, labelpad=5)
ax.set_ylabel("Discriminant axis projection\n(control ← → tinnitus)", fontsize=10, labelpad=5)
ax.set_title("HQ score vs neural discriminant axis  (tinnitus subjects, non-Zurich)\n"
             "Does hyperacusis severity predict where subjects fall on the TP–TN neural axis?",
             fontsize=10.5, fontweight="semibold", pad=8)
ax.legend(frameon=False, fontsize=9)
_ax_style(ax)

fig.savefig(FIGURES_DIR / "hq_vs_disc_proj.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved hq_vs_disc_proj.pdf")


# ── Logistic regression: FN ~ HQ + HF-PTA + age + sex ───────────────────────
print("\nLogistic regression: FN ~ HQ_SCORE + PTA4_HF + age + sex …")

nz_tin_lr = nz_tin.dropna(subset=["hq_score", "PTA4_HF", "age", "sex"]).copy()
nz_tin_lr["fn_binary"] = (nz_tin_lr["outcome"] == "FN").astype(float)

X_lr = sm.add_constant(nz_tin_lr[["hq_score", "PTA4_HF", "age", "sex"]].astype(float))
logit_model = sm.Logit(nz_tin_lr["fn_binary"].values, X_lr.values,
                       missing="drop").fit(disp=0)

# Print with manual labels
coef_names = ["const", "hq_score", "PTA4_HF", "age", "sex"]
print(f"\n{'Variable':15s}  {'OR':>7}  {'95% CI':>17}  {'p':>8}")
print("-" * 55)
for i, var in enumerate(coef_names):
    beta    = logit_model.params[i]
    ci      = logit_model.conf_int()[i]
    p_coef  = logit_model.pvalues[i]
    or_val  = np.exp(beta)
    or_lo   = np.exp(ci[0])
    or_hi   = np.exp(ci[1])
    print(f"  {var:13s}  {or_val:6.3f}  [{or_lo:.3f}, {or_hi:.3f}]  "
          f"p={p_coef:.4f}  {_sig_str(p_coef)}")

mcfadden_r2 = 1 - logit_model.llf / logit_model.llnull
print(f"\nMcFadden R² = {mcfadden_r2:.4f},  LLR p = {logit_model.llr_pvalue:.4f}")
print(f"n = {len(nz_tin_lr)}")


# ── Final summary ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("HYPERACUSIS ANALYSIS SUMMARY")
print(f"{'='*60}")
print(f"Non-Zurich subjects with HQ: {len(df_nozue)}")
print(f"Figure 1  — HQ group comparison: FN vs TP d={d_fn_tp:.3f}  FDR {_sig_str(mwu_fdr[0])}")
print(f"Figure 2  — HQ vs HF-PTA scatter (tinnitus)")
print(f"Figure 3  — FN rates by HQ quartile: "
      + "  ".join([f"Q{i+1}={fn_rates[i]:.0f}%" for i in range(n_q)]))
print(f"Figure 4  — Partial r: HQ|HF-PTA r={r_hq_adj:.3f} {_sig_str(p_hq_adj)};  "
      f"HF-PTA|HQ r={r_pta_adj:.3f} {_sig_str(p_pta_adj)}")
print(f"Figure 5  — HQ vs disc_proj: r={r_disc:.3f} {_sig_str(p_disc)}")
print(f"\nAll figures saved to: {FIGURES_DIR}")
