"""
31_loudness_frequency_analysis.py

Correlates tinnitus perceptual characteristics (subjective loudness and pitch)
with classifier outputs (predicted probability, SHAP signal strength) and
audiometric profile.

Key data:
  tschq_5  : subjective loudness (NRS 1–10), n=267 tinnitus subjects
  tschq_17 : tinnitus pitch (kHz), n=268 tinnitus subjects

Produces two publication-quality figures:

  loudness_main.pdf
      (A) Predicted probability vs. loudness — scatter + OLS + CI
      (B) SHAP signal vs. loudness     — scatter + OLS + CI
      (C) Loudness: TP vs. FN          — back-to-back raincloud

  frequency_main.pdf
      (A) Tinnitus pitch distribution  — histogram + KDE by frequency band
      (B) Predicted probability by frequency band — violin strip
      (C) Tinnitus pitch vs. HF-PTA    — scatter + OLS + CI (only significant link)

Run from src/:  python 31_loudness_frequency_analysis.py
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
from scipy.stats import gaussian_kde, mannwhitneyu, kruskal, spearmanr
from scipy.stats import t as t_dist

# ── Paths ─────────────────────────────────────────────────────────────────────
TINNORM_DIR  = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
CLF_DIR      = TINNORM_DIR / "clfs" / "J_bands_pli_lgbm"
SHAP_DIR     = TINNORM_DIR / "results" / "tables"
FIGURES_DIR  = TINNORM_DIR / "results" / "figures" / "31_loudness_freq"
MATERIAL     = Path(__file__).resolve().parent.parent / "material"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Colors ────────────────────────────────────────────────────────────────────
LOUD_COLORS = {
    "Quiet (≤10 dB)":    "#82B4E8",
    "Moderate (11–40)":  "#F4A460",
    "Loud (>40 dB)":     "#D62728",
}
LAT_COLORS = {
    "Bilateral": "#6A3D9A",
    "Right":     "#33A02C",
    "Left":      "#FF7F00",
}
FREQ_COLORS = {
    "Low (<2 kHz)":   "#4393C3",
    "Mid (2–8 kHz)":  "#F4A460",
    "High (>8 kHz)":  "#CB181D",
}
C_TP = "#2171B5"
C_FN = "#CB181D"

# ── Load & merge data ─────────────────────────────────────────────────────────
print("Loading data …")
master = pd.read_csv(MATERIAL / "master_clean.csv")
y_prob = np.load(CLF_DIR / "y_prob.npy")
y      = np.load(CLF_DIR / "y.npy").astype(int)
y_pred = np.load(CLF_DIR / "y_pred.npy").astype(int)
sv     = np.load(SHAP_DIR / "shap_values.npy")

master["prob_tinnitus"] = y_prob
master["y_true"]        = y
master["y_pred"]        = y_pred
master["mean_abs_shap"] = np.abs(sv[:, :, 1]).mean(axis=1)
correct = master.y_true == master.y_pred
master["outcome"] = np.where(
    (master.y_true == 1) &  correct, "TP",
    np.where((master.y_true == 0) &  correct, "TN",
    np.where((master.y_true == 1) & ~correct, "FN", "FP")))

# ── Audiometry data (tinnitus pitch matching & loudness matching) ──────────────
_aud_sites = ["AUS", "DUB", "GHE", "ILL", "REG", "TUE", "ZUE"]
_aud_dfs = []
for _s in _aud_sites:
    _df = pd.read_excel(MATERIAL / "audiograms" / f"Audiometry_data_TIDE_{_s}.xlsx")
    _df.rename(columns={"Subject ID": "subject_id"}, inplace=True)
    _df["_site"] = _s
    _aud_dfs.append(_df)
aud = pd.concat(_aud_dfs, ignore_index=True)
aud["subject_id"] = pd.to_numeric(aud["subject_id"], errors="coerce")
aud = aud.dropna(subset=["subject_id"])
aud["subject_id"] = aud["subject_id"].astype(int)
for _c in ["RE_TinFreq", "LE_TinFreq", "RE_TinLoudness", "LE_TinLoudness"]:
    aud[_c] = pd.to_numeric(aud[_c], errors="coerce")

# Illinois site stored frequency in kHz; all others in Hz → unify to Hz
aud.loc[aud["_site"] == "ILL", "RE_TinFreq"] *= 1000
aud.loc[aud["_site"] == "ILL", "LE_TinFreq"] *= 1000

# Mean of both ears (NaN where both missing; uses available ear otherwise)
aud["TinFreq_hz"]       = aud[["RE_TinFreq",    "LE_TinFreq"]].mean(axis=1)
aud["TinLoudness_dBSL"] = aud[["RE_TinLoudness", "LE_TinLoudness"]].mean(axis=1)

# kHz column; filter implausible values (<100 Hz or >20 kHz)
aud["TinFreq_kHz"] = aud["TinFreq_hz"] / 1000.0
aud.loc[aud["TinFreq_kHz"] < 0.1,  "TinFreq_kHz"] = np.nan
aud.loc[aud["TinFreq_kHz"] > 20.0, "TinFreq_kHz"] = np.nan

# Per-ear kHz (for bilateral analysis)
aud["RE_TinFreq_kHz"] = aud["RE_TinFreq"] / 1000.0
aud["LE_TinFreq_kHz"] = aud["LE_TinFreq"] / 1000.0
aud.loc[aud["RE_TinFreq_kHz"] < 0.1, "RE_TinFreq_kHz"] = np.nan
aud.loc[aud["LE_TinFreq_kHz"] < 0.1, "LE_TinFreq_kHz"] = np.nan

# Laterality (based on which ears have frequency data)
_has_RE = aud["RE_TinFreq_kHz"].notna()
_has_LE = aud["LE_TinFreq_kHz"].notna()
aud["laterality"] = "None"
aud.loc[_has_RE & _has_LE,  "laterality"] = "Bilateral"
aud.loc[_has_RE & ~_has_LE, "laterality"] = "Right"
aud.loc[~_has_RE & _has_LE, "laterality"] = "Left"

# Merge into master
df = master.merge(
    aud[["subject_id", "TinFreq_kHz", "TinLoudness_dBSL",
         "RE_TinFreq_kHz", "LE_TinFreq_kHz",
         "RE_TinLoudness", "LE_TinLoudness", "laterality"]],
    on="subject_id", how="left")
tin = df[df.y_true == 1].copy()

# Loudness severity bins (dB SL)
loud_bins   = [-np.inf, 10, 40, np.inf]
loud_labels = ["Quiet (≤10 dB)", "Moderate (11–40)", "Loud (>40 dB)"]
tin["loud_bin"] = pd.cut(tin["TinLoudness_dBSL"], bins=loud_bins, labels=loud_labels)

# Pitch: bin into audiometric frequency bands
tin["pitch_clean"] = tin["TinFreq_kHz"]
freq_bins   = [0, 2, 8, 100]
freq_labels = ["Low (<2 kHz)", "Mid (2–8 kHz)", "High (>8 kHz)"]
tin["freq_band"] = pd.cut(tin["pitch_clean"], bins=freq_bins, labels=freq_labels)

print(f"Tinnitus subjects with loudness: {tin['TinLoudness_dBSL'].notna().sum()}")
print(f"Tinnitus subjects with pitch:    {tin['pitch_clean'].notna().sum()}")
print(f"Laterality: {tin['laterality'].value_counts().to_dict()}")
print("Freq band counts:\n", tin["freq_band"].value_counts().to_string())

# ── Helpers ───────────────────────────────────────────────────────────────────

def _style_ax(ax, xlabel="", ylabel="", grid=True):
    ax.set_xlabel(xlabel, fontsize=10, labelpad=5)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=5)
    ax.tick_params(axis="both", labelsize=9, length=3, color="#888888")
    for sp in ax.spines.values():
        sp.set_color("#888888")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)


def _ols_ci(x, y, n_pts=300, ci=0.95):
    """OLS fit with pointwise confidence band. Returns (x_fit, y_fit, lo, hi)."""
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 5:
        return None, None, None, None
    A = np.vstack([np.ones(n), x]).T
    beta, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    resid   = y - A @ beta
    s2      = (resid @ resid) / (n - 2)
    x_fit   = np.linspace(x.min(), x.max(), n_pts)
    A_fit   = np.vstack([np.ones(n_pts), x_fit]).T
    se      = np.sqrt(s2 * np.einsum("ij,jk,ik->i",
                                      A_fit, np.linalg.inv(A.T @ A), A_fit))
    t_c     = t_dist.ppf((1 + ci) / 2, df=n - 2)
    y_fit   = A_fit @ beta
    return x_fit, y_fit, y_fit - t_c * se, y_fit + t_c * se


def _scatter_ols(ax, x, y, colors=None, color_single="#555555",
                 line_color="#333333", ci_color="#888888",
                 xlabel="", ylabel="", spearman=True, s=22, alpha=0.65,
                 jitter_x=0.0, seed=42):
    """Scatter + OLS + CI + optional Spearman annotation."""
    rng  = np.random.default_rng(seed)
    mask = ~(np.isnan(x) | np.isnan(y))
    xv, yv = x[mask], y[mask]
    jit  = rng.uniform(-jitter_x, jitter_x, size=xv.shape) if jitter_x > 0 else 0
    c    = colors[mask] if colors is not None else color_single
    ax.scatter(xv + jit, yv, c=c, s=s, alpha=alpha,
               linewidths=0, zorder=3, rasterized=True)

    x_fit, y_fit, lo, hi = _ols_ci(xv, yv)
    if x_fit is not None:
        ax.plot(x_fit, y_fit, color=line_color, lw=1.8, zorder=4)
        ax.fill_between(x_fit, lo, hi, color=ci_color, alpha=0.18, zorder=2)

    if spearman:
        r, p = spearmanr(xv.astype(float), yv.astype(float))
        p_str = "< 0.001" if p < 0.001 else f"= {p:.3f}"
        ax.text(0.97, 0.04, f"ρ = {r:.3f},  p {p_str}\nn = {mask.sum()}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color="#444444",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC",
                          alpha=0.8, lw=0.8))
    _style_ax(ax, xlabel=xlabel, ylabel=ylabel)


def _kde_curve(data, n=400, pad=0.05):
    data = np.asarray(data.dropna() if hasattr(data, "dropna") else data)
    if len(data) < 4:
        return None, None
    lo = data.min() - pad * data.std()
    hi = data.max() + pad * data.std()
    x  = np.linspace(lo, hi, n)
    return x, gaussian_kde(data, bw_method="scott")(x)


def _half_violin(ax, data, xc, color, side="right", width=0.32, alpha=0.72):
    x, kde = _kde_curve(data)
    if x is None:
        return
    kde_n = kde / kde.max() * width
    if side == "right":
        ax.fill_betweenx(x, xc, xc + kde_n, color=color, alpha=alpha, zorder=2)
        ax.plot(xc + kde_n, x, color=color, lw=1.5, zorder=3)
    else:
        ax.fill_betweenx(x, xc - kde_n, xc, color=color, alpha=alpha, zorder=2)
        ax.plot(xc - kde_n, x, color=color, lw=1.5, zorder=3)


def _iqr_box(ax, data, xc, color, hw=0.04):
    vals = np.asarray(data.dropna())
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    iqr  = q3 - q1
    lo_w = max(vals[vals >= q1 - 1.5 * iqr].min(), vals.min())
    hi_w = min(vals[vals <= q3 + 1.5 * iqr].max(), vals.max())
    ax.plot([xc, xc], [lo_w, q1], color=color, lw=1.4, zorder=5)
    ax.plot([xc, xc], [q3, hi_w], color=color, lw=1.4, zorder=5)
    rect = plt.Rectangle((xc - hw, q1), 2 * hw, iqr,
                          facecolor="white", edgecolor=color, lw=1.6, zorder=5)
    ax.add_patch(rect)
    ax.plot([xc - hw, xc + hw], [med, med], color=color, lw=2.4, zorder=6)


def _strip(ax, data, xc, color, side="right", offset=0.12, s=14,
           alpha=0.6, seed=42):
    rng  = np.random.default_rng(seed)
    vals = np.asarray(data.dropna())
    jit  = rng.uniform(0.01, offset, size=len(vals))
    xpos = xc + jit if side == "right" else xc - jit
    ax.scatter(xpos, vals, color=color, s=s, alpha=alpha,
               linewidths=0, zorder=4, rasterized=True)


def _mw_bracket(ax, da, db, xa, xb, fontsize=8.5):
    _, p = mannwhitneyu(da.dropna(), db.dropna(), alternative="two-sided")
    label = "p < 0.001" if p < 0.001 else (f"p = {p:.3f}" if p < 0.05 else f"p = {p:.2f}  n.s.")
    y_top = max(da.dropna().max(), db.dropna().max())
    h     = y_top * 0.06
    y0    = y_top + h * 0.5
    ax.plot([xa, xa, xb, xb], [y0, y0 + h, y0 + h, y0], color="#444444", lw=1.0)
    ax.text((xa + xb) / 2, y0 + h * 1.1, label,
            ha="center", va="bottom", fontsize=fontsize, color="#333333")


# ── Shared box/strip style (reused in both figures) ───────────────────────────
BOX_KW_G  = dict(width=0.50, fliersize=0, linewidth=1.1,
                 boxprops=dict(alpha=0.50),
                 medianprops=dict(color="white", linewidth=2.0),
                 whiskerprops=dict(linewidth=1.0, alpha=0.8),
                 capprops=dict(linewidth=1.0, alpha=0.8))
STRIP_KW_G = dict(size=2.8, alpha=0.35, jitter=0.14, linewidth=0, zorder=3)

# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 – Loudness analysis
# ══════════════════════════════════════════════════════════════════════════════
print("\nPlotting Figure 1: loudness analysis …")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.18, wspace=0.44)

dot_colors = tin["loud_bin"].astype(object).map(LOUD_COLORS).fillna("#AAAAAA").values

# Dynamic xlim from actual dB SL range
_loud_valid = tin["TinLoudness_dBSL"].dropna()
loud_xmin = float(_loud_valid.min()) - 4
loud_xmax = float(_loud_valid.max()) + 4

# ── Panel A: prob_tinnitus vs loudness (dB SL) ───────────────────────────────
ax = axes[0]
_scatter_ols(
    ax,
    tin["TinLoudness_dBSL"].astype(float).values,
    tin["prob_tinnitus"].astype(float).values,
    colors=dot_colors,
    line_color="#333333", ci_color="#888888",
    xlabel="Tinnitus loudness (dB SL)",
    ylabel="Predicted probability (tinnitus)",
    jitter_x=0.0, s=14, alpha=0.45, spearman=False,
)
ax.set_title("Classifier output vs. loudness", fontsize=11,
             fontweight="semibold", pad=7)
ax.set_xlim(loud_xmin, loud_xmax)
ax.set_ylim(-0.05, 1.10)
for bin_label, col in LOUD_COLORS.items():
    sub_m = tin[tin.loud_bin == bin_label].dropna(
        subset=["TinLoudness_dBSL", "prob_tinnitus"])
    if len(sub_m) >= 3:
        ax.scatter(float(sub_m["TinLoudness_dBSL"].median()),
                   float(sub_m["prob_tinnitus"].median()),
                   s=110, color=col, zorder=7,
                   edgecolors="#222222", linewidths=1.3, marker="D")

# ── Panel B: mean |SHAP| vs loudness (dB SL) ─────────────────────────────────
ax = axes[1]
_scatter_ols(
    ax,
    tin["TinLoudness_dBSL"].astype(float).values,
    tin["mean_abs_shap"].astype(float).values,
    colors=dot_colors,
    line_color="#333333", ci_color="#888888",
    xlabel="Tinnitus loudness (dB SL)",
    ylabel="Mean |SHAP| value",
    jitter_x=0.0, s=14, alpha=0.45, spearman=False,
)
ax.set_title("EEG signal strength vs. loudness", fontsize=11,
             fontweight="semibold", pad=7)
ax.set_xlim(loud_xmin, loud_xmax)
for bin_label, col in LOUD_COLORS.items():
    sub_m = tin[tin.loud_bin == bin_label].dropna(
        subset=["TinLoudness_dBSL", "mean_abs_shap"])
    if len(sub_m) >= 3:
        ax.scatter(float(sub_m["TinLoudness_dBSL"].median()),
                   float(sub_m["mean_abs_shap"].median()),
                   s=110, color=col, zorder=7,
                   edgecolors="#222222", linewidths=1.3, marker="D")

# ── Panel C: TP vs FN loudness – seaborn boxplot+strip style ─────────────────
ax = axes[2]
out_order   = ["TP", "FN"]
out_palette = {"TP": C_TP, "FN": C_FN}
loud_df = (tin[["outcome", "TinLoudness_dBSL"]]
           .loc[tin["outcome"].isin(out_order)]
           .dropna(subset=["TinLoudness_dBSL"]))

sns.boxplot(data=loud_df, x="outcome", y="TinLoudness_dBSL",
            order=out_order, palette=out_palette, ax=ax, **BOX_KW_G)
sns.stripplot(data=loud_df, x="outcome", y="TinLoudness_dBSL",
              order=out_order, palette=out_palette, ax=ax, **STRIP_KW_G)
n_tp = int((loud_df.outcome == "TP").sum())
n_fn = int((loud_df.outcome == "FN").sum())
for xi, grp in enumerate(out_order):
    vals = loud_df.loc[loud_df.outcome == grp, "TinLoudness_dBSL"].values
    if len(vals):
        ax.plot(xi, vals.mean(), "D", color="white", markeredgecolor="#222222",
                markersize=6, markeredgewidth=1.2, zorder=6)
ax.set_xticks([0, 1])
ax.set_xticklabels([f"TP\n(n={n_tp})", f"FN\n(n={n_fn})"], fontsize=10)
ax.set_xlim(-0.6, 1.6)
ax.set_xlabel("")
ax.set_ylabel("Tinnitus loudness (dB SL)", fontsize=10, labelpad=5)
ax.set_title("Loudness: correctly vs.\nmissed tinnitus", fontsize=11,
             fontweight="semibold", pad=7)
_style_ax(ax, grid=True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(left=False)

fig.savefig(FIGURES_DIR / "loudness_main.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved loudness_main.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 – Frequency / pitch analysis
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Figure 2: frequency analysis …")

band_order = ["Low (<2 kHz)", "Mid (2–8 kHz)", "High (>8 kHz)"]
BOX_KW, STRIP_KW = BOX_KW_G, STRIP_KW_G

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.18, wspace=0.44)

# ── Panel A: pitch distribution – advanced histogram ──────────────────────────
ax = axes[0]
pitch_valid = tin["pitch_clean"].dropna()
log_bins = np.logspace(np.log10(0.18), np.log10(40), 28)

# Subtle background band shading
ax.axvspan(0.18, 2,  color=FREQ_COLORS["Low (<2 kHz)"],   alpha=0.07, zorder=0)
ax.axvspan(2,    8,  color=FREQ_COLORS["Mid (2–8 kHz)"],  alpha=0.07, zorder=0)
ax.axvspan(8,   40,  color=FREQ_COLORS["High (>8 kHz)"],  alpha=0.07, zorder=0)

# Stacked histogram bars
for band in band_order:
    sub = tin.loc[(tin.freq_band == band) & (tin.pitch_clean <= 40),
                  "pitch_clean"].dropna()
    if len(sub):
        ax.hist(sub, bins=log_bins, color=FREQ_COLORS[band],
                alpha=0.68, edgecolor="white", linewidth=0.4, zorder=2)

ax.set_xscale("log")
ax.set_xlim(0.18, 40)

# Per-band KDE overlay (computed in log10 space, scaled to count)
bin_width_log10 = (np.log10(40) - np.log10(0.18)) / 27
for band in band_order:
    sub = tin.loc[(tin.freq_band == band) & (tin.pitch_clean <= 40),
                  "pitch_clean"].dropna()
    if len(sub) < 5:
        continue
    try:
        log_arr = np.log10(sub.values)
        kde_fn  = gaussian_kde(log_arr, bw_method=0.38)
        xg_log  = np.linspace(np.log10(0.18), np.log10(40), 300)
        kde_cnt = kde_fn(xg_log) * len(sub) * bin_width_log10
        ax.plot(10 ** xg_log, kde_cnt, color=FREQ_COLORS[band],
                lw=2.0, zorder=5, alpha=0.92)
    except Exception:
        pass

# Band boundary dotted lines
for khz in [2, 8]:
    ax.axvline(khz, color="#777777", lw=0.8, ls=":", alpha=0.65, zorder=3)

# Median line
med_pitch = pitch_valid[pitch_valid <= 40].median()
ax.axvline(med_pitch, color="#333333", lw=1.4, ls=(0, (5, 3)), zorder=4)

_style_ax(ax, grid=False)
ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16, 32])
ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "16", "32"], fontsize=8.5)
ax.set_xlabel("Tinnitus pitch (kHz, log scale)", fontsize=10, labelpad=5)
ax.set_ylabel("Count", fontsize=10, labelpad=5)
ax.set_title("Tinnitus pitch distribution", fontsize=11, fontweight="semibold", pad=7)

ymax_a = ax.get_ylim()[1]
ax.text(med_pitch * 1.12, ymax_a * 0.96,
        f"Median\n{med_pitch:.0f} kHz", fontsize=7.5, va="top",
        color="#444444", zorder=8)

# ── Panel B: prob_tinnitus by band – script-19 seaborn style ─────────────────
ax = axes[1]
b_pal  = {b: FREQ_COLORS[b] for b in band_order}
sub_b  = (tin[["freq_band", "prob_tinnitus"]].copy()
           .assign(freq_band=lambda d: d["freq_band"].astype(str))
           .loc[lambda d: d["freq_band"].isin(band_order)]
           .dropna())

sns.boxplot(data=sub_b, x="freq_band", y="prob_tinnitus",
            order=band_order, palette=b_pal, ax=ax, **BOX_KW)
sns.stripplot(data=sub_b, x="freq_band", y="prob_tinnitus",
              order=band_order, palette=b_pal, ax=ax, **STRIP_KW)

for xi, band in enumerate(band_order):
    vals = sub_b.loc[sub_b.freq_band == band, "prob_tinnitus"].values
    if len(vals):
        ax.plot(xi, vals.mean(), "D", color="white", markeredgecolor="#222222",
                markersize=6, markeredgewidth=1.2, zorder=6)

tick_labels = []
for band in band_order:
    short, khz = band.split(" ")[0], " ".join(band.split(" ")[1:])
    n_c = int((sub_b.freq_band == band).sum())
    tick_labels.append(f"{short}\n{khz}\n(n={n_c})")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(tick_labels, fontsize=8.5)
ax.set_xlim(-0.6, 2.6)
ax.set_ylim(-0.05, 1.10)
ax.set_xlabel("")
ax.set_ylabel("Predicted probability (tinnitus)", fontsize=10, labelpad=5)
ax.set_title("Classifier output by frequency band", fontsize=11,
             fontweight="semibold", pad=7)

_style_ax(ax, grid=True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(left=False)

# ── Panel C: pitch vs HF-PTA – advanced scatter ───────────────────────────────
ax = axes[2]
tin_pc     = tin[tin.pitch_clean.notna() & tin.PTA4_HF.notna()].copy()
tin_pc_cap = tin_pc[tin_pc.pitch_clean <= 40].copy()
dot_colors = (tin_pc_cap["freq_band"].astype(object)
              .map(FREQ_COLORS).fillna("#AAAAAA").values)

# Scatter (smaller, more transparent to let centroids stand out)
ax.scatter(tin_pc_cap["pitch_clean"].values, tin_pc_cap["PTA4_HF"].values,
           c=dot_colors, s=14, alpha=0.42, linewidths=0, zorder=3, rasterized=True)

# OLS in log10(x) space so the fit line is linear on the log x-axis
xv_log = np.log10(tin_pc_cap["pitch_clean"].astype(float).values)
yv     = tin_pc_cap["PTA4_HF"].astype(float).values
x_fit_log, y_fit, lo_fit, hi_fit = _ols_ci(xv_log, yv)
if x_fit_log is not None:
    ax.plot(10 ** x_fit_log, y_fit, color="#333333", lw=1.8, zorder=4)
    ax.fill_between(10 ** x_fit_log, lo_fit, hi_fit,
                    color="#888888", alpha=0.16, zorder=2)

# Per-band median diamond markers
band_centroids = []
for band in band_order:
    sub_c = tin_pc_cap[tin_pc_cap.freq_band == band]
    if len(sub_c) >= 3:
        mx = float(sub_c["pitch_clean"].median())
        my = float(sub_c["PTA4_HF"].median())
        band_centroids.append((band, mx, my, len(sub_c)))
        ax.scatter(mx, my, s=150, color=FREQ_COLORS[band], zorder=7,
                   edgecolors="#222222", linewidths=1.3, marker="D")

# Hearing impairment reference line (25 dB HL = mild-HL boundary)
ax.axhline(25, color="#AAAAAA", lw=0.9, ls=":", zorder=2)
ax.text(0.21, 26.5, "Mild HL threshold", fontsize=7, color="#AAAAAA", va="bottom")

ax.set_xscale("log")
ax.set_xlim(0.18, 40)
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16, 32])
ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "16", "32"], fontsize=8.5)
ax.set_xlabel("Tinnitus pitch (kHz, log scale)", fontsize=10, labelpad=5)
ax.set_ylabel("HF-PTA (dB HL)", fontsize=10, labelpad=5)
ax.set_title("Tinnitus pitch vs. HF hearing loss", fontsize=11,
             fontweight="semibold", pad=7)
_style_ax(ax, grid=True)

fig.suptitle("Tinnitus pitch: distribution, classifier output, and audiometric link",
             fontsize=12, fontweight="bold", y=0.98)

fig.savefig(FIGURES_DIR / "frequency_main.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved frequency_main.pdf")

# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 – Bilateral tinnitus analysis
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Figure 3: bilateral analysis …")

# Bilateral subset (both ears measured)
bil = tin[tin.laterality == "Bilateral"].copy()
bil = bil.dropna(subset=["RE_TinFreq_kHz", "LE_TinFreq_kHz"])
print(f"  Bilateral subjects (freq available): {len(bil)}")
bil_loud = tin[tin.laterality == "Bilateral"].dropna(
    subset=["RE_TinLoudness", "LE_TinLoudness"]).copy()
print(f"  Bilateral subjects (loudness available): {len(bil_loud)}")

# Laterality order for Panel A (only groups with data)
lat_present = [g for g in ["Bilateral", "Right", "Left"]
               if (tin.laterality == g).sum() >= 3]
lat_pal = {g: LAT_COLORS[g] for g in lat_present}

fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.18, wspace=0.44)

# ── Panel A: predicted probability by laterality ──────────────────────────────
ax = axes[0]
lat_df = (tin[["laterality", "prob_tinnitus"]]
          .loc[tin["laterality"].isin(lat_present)]
          .dropna())
sns.boxplot(data=lat_df, x="laterality", y="prob_tinnitus",
            order=lat_present, palette=lat_pal, ax=ax, **BOX_KW_G)
sns.stripplot(data=lat_df, x="laterality", y="prob_tinnitus",
              order=lat_present, palette=lat_pal, ax=ax, **STRIP_KW_G)
for xi, grp in enumerate(lat_present):
    vals = lat_df.loc[lat_df.laterality == grp, "prob_tinnitus"].values
    if len(vals):
        ax.plot(xi, vals.mean(), "D", color="white", markeredgecolor="#222222",
                markersize=6, markeredgewidth=1.2, zorder=6)
tick_labs = [f"{g}\n(n={(lat_df.laterality==g).sum()})" for g in lat_present]
ax.set_xticks(range(len(lat_present)))
ax.set_xticklabels(tick_labs, fontsize=9)
ax.set_xlim(-0.6, len(lat_present) - 0.4)
ax.set_ylim(-0.05, 1.10)
ax.set_xlabel("")
ax.set_ylabel("Predicted probability (tinnitus)", fontsize=10, labelpad=5)
ax.set_title("Classifier output\nby tinnitus laterality", fontsize=11,
             fontweight="semibold", pad=7)
_style_ax(ax, grid=True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(left=False)

# ── Panel B: RE vs LE pitch in bilateral subjects (colored by TP/FN) ──────────
ax = axes[1]
out_c = {"TP": C_TP, "FN": C_FN, "TN": "#888888", "FP": "#888888"}
bil_tp_fn = bil[bil.outcome.isin(["TP", "FN"])].copy()

for outcome, grp_df in bil_tp_fn.groupby("outcome"):
    ax.scatter(grp_df["RE_TinFreq_kHz"].values,
               grp_df["LE_TinFreq_kHz"].values,
               c=out_c[outcome], s=18, alpha=0.55, linewidths=0,
               label=outcome, zorder=3, rasterized=True)

# Unity line (RE = LE)
lim_max = float(bil[["RE_TinFreq_kHz", "LE_TinFreq_kHz"]].max().max()) * 1.1
lim_max = min(lim_max, 20)
ax.plot([0.1, lim_max], [0.1, lim_max], color="#AAAAAA", lw=1.0,
        ls="--", zorder=2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.18, lim_max)
ax.set_ylim(0.18, lim_max)
_log_ticks = [t for t in [0.25, 0.5, 1, 2, 4, 8, 16] if t <= lim_max]
ax.set_xticks(_log_ticks)
ax.set_yticks(_log_ticks)
ax.set_xticklabels([str(t) for t in _log_ticks], fontsize=8.5)
ax.set_yticklabels([str(t) for t in _log_ticks], fontsize=8.5)
ax.set_xlabel("Right-ear pitch (kHz)", fontsize=10, labelpad=5)
ax.set_ylabel("Left-ear pitch (kHz)", fontsize=10, labelpad=5)
ax.set_title("Pitch concordance\n(bilateral subjects)", fontsize=11,
             fontweight="semibold", pad=7)
# Spearman concordance
_mask_b = bil["RE_TinFreq_kHz"].notna() & bil["LE_TinFreq_kHz"].notna()
if _mask_b.sum() > 5:
    _r, _p = spearmanr(np.log10(bil.loc[_mask_b, "RE_TinFreq_kHz"]),
                       np.log10(bil.loc[_mask_b, "LE_TinFreq_kHz"]))
    _p_s = "< 0.001" if _p < 0.001 else f"= {_p:.3f}"
    ax.text(0.04, 0.97, f"ρ = {_r:.3f}\np {_p_s}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color="#444444")
_style_ax(ax, grid=True)

# ── Panel C: pitch asymmetry (|RE − LE|) by outcome ──────────────────────────
ax = axes[2]
bil["pitch_asym"] = np.abs(bil["RE_TinFreq_kHz"] - bil["LE_TinFreq_kHz"])
bil_loud["loud_asym"] = np.abs(bil_loud["RE_TinLoudness"] - bil_loud["LE_TinLoudness"])

# Use a twin axis: left = pitch asymmetry (kHz), right panel shows loudness asym
asym_order = ["TP", "FN"]
asym_pal   = {"TP": C_TP, "FN": C_FN}

asym_df = bil[bil.outcome.isin(asym_order)][["outcome", "pitch_asym"]].dropna()
sns.boxplot(data=asym_df, x="outcome", y="pitch_asym",
            order=asym_order, palette=asym_pal, ax=ax, **BOX_KW_G)
sns.stripplot(data=asym_df, x="outcome", y="pitch_asym",
              order=asym_order, palette=asym_pal, ax=ax, **STRIP_KW_G)
for xi, grp in enumerate(asym_order):
    vals = asym_df.loc[asym_df.outcome == grp, "pitch_asym"].values
    if len(vals):
        ax.plot(xi, vals.mean(), "D", color="white", markeredgecolor="#222222",
                markersize=6, markeredgewidth=1.2, zorder=6)

n_tp_a = int((asym_df.outcome == "TP").sum())
n_fn_a = int((asym_df.outcome == "FN").sum())
ax.set_xticks([0, 1])
ax.set_xticklabels([f"TP\n(n={n_tp_a})", f"FN\n(n={n_fn_a})"], fontsize=10)
ax.set_xlim(-0.6, 1.6)
ax.set_xlabel("")
ax.set_ylabel("|RE − LE| pitch (kHz)", fontsize=10, labelpad=5)
ax.set_title("Inter-ear pitch asymmetry\n(bilateral, TP vs FN)", fontsize=11,
             fontweight="semibold", pad=7)
_style_ax(ax, grid=True)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(left=False)

fig.suptitle("Bilateral tinnitus: laterality, pitch concordance, and ear asymmetry",
             fontsize=12, fontweight="bold", y=0.98)

fig.savefig(FIGURES_DIR / "bilateral_analysis.pdf", dpi=300, bbox_inches="tight")
plt.close(fig)
print("  saved bilateral_analysis.pdf")

print("\nAll figures saved to:", FIGURES_DIR)
