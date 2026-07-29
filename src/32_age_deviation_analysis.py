"""
32_age_deviation_analysis.py — Age-deviation relationship analysis.

Tests whether normative Mahalanobis deviation in top SHAP features correlates
with age, within each group separately, and whether age moderates the
tinnitus-control deviation gap (age × group interaction).

Analyses:
  A. Spearman correlations: age vs deviation, per group, for top-N SHAP
     features. FDR correction across all feature × group tests.
  B. Age × Group OLS interaction: does the tinnitus-control gap widen with age?
     Interaction term: age_centred × group.
  C. Feature-level trajectory plots (LOWESS + scatter, top 6 SHAP features).
  D. Global summary: mean deviation across all 680 features vs age,
     tinnitus vs control.

Output:
  → tables/age_deviation_stats.csv
  → tables/age_interaction_stats.csv
  → figures/32_age_deviation/age_deviation_trajectories.pdf
  → figures/32_age_deviation/age_deviation_global.pdf
"""

import re
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from statsmodels.formula.api import ols
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests


# ── Paths ──────────────────────────────────────────────────────────────────────

TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
RESULTS_DIR = TINNORM_DIR / "results"
TABLES_DIR  = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures" / "32_age_deviation"
MATERIAL_DIR = Path("../material")

FEAT_CSV  = TINNORM_DIR / "diffusive_mm" / "source_preproc_2_pli_bands.csv"
MASTER_CSV = MATERIAL_DIR / "master_clean.csv"
SHAP_CSV  = TABLES_DIR / "shap_mean_abs.csv"

N_TOP      = 10
LOWESS_FRAC = 0.45
CTRL_COLOR  = "#1f77b4"
TIN_COLOR   = "#C99700"

BAND_LABELS = {
    "delta": "δ", "theta": "θ",
    "alpha_0": "α₀", "alpha_1": "α₁", "alpha_2": "α₂",
    "beta_0": "β₀", "beta_1": "β₁", "beta_2": "β₂", "beta_3": "β₃",
    "gamma": "γ",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _stars(p):
    if pd.isna(p): return ""
    if p < 0.001:  return "***"
    if p < 0.01:   return "**"
    if p < 0.05:   return "*"
    return "n.s."


def _feat_label(feat):
    m = re.match(r'^(.+)-(lh|rh)_(.+)$', feat)
    if m:
        roi, hemi, band = m.group(1), m.group(2), m.group(3)
        return f"{roi}-{hemi} × {BAND_LABELS.get(band, band)}"
    return feat


def _despine(ax):
    ax.spines[["right", "top"]].set_visible(False)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_data():
    df = pd.read_csv(FEAT_CSV)
    df.rename(columns={"subject_ids": "subject_id"}, inplace=True)
    df["subject_id"] = df["subject_id"].astype(str)

    master = pd.read_csv(MASTER_CSV)
    master["subject_id"] = master["subject_id"].astype(str)
    keep = [c for c in ["subject_id", "age", "site", "PTA4_HF"]
            if c in master.columns]
    df = df.merge(master[keep], on="subject_id", how="left")

    n_ctrl = int((df["group"] == 0).sum())
    n_tin  = int((df["group"] == 1).sum())
    print(f"  {len(df)} subjects  (ctrl={n_ctrl}, tinnitus={n_tin})")
    print(f"  Age: {df['age'].min():.0f}–{df['age'].max():.0f} "
          f"yr  (mean={df['age'].mean():.1f}, SD={df['age'].std():.1f})")
    return df


def load_top_shap(n: int = N_TOP) -> list:
    df_s = pd.read_csv(SHAP_CSV)
    feats = df_s.head(n)["feature"].tolist()
    print(f"  Top-{n} SHAP features: {[_feat_label(f) for f in feats[:3]]} ...")
    return feats


# ── Analysis A: Spearman correlations ─────────────────────────────────────────

def analysis_a_spearman(df, features):
    print("\n── A. Spearman age × deviation correlations ────────────────────────")

    ctrl_mask = df["group"] == 0
    tin_mask  = df["group"] == 1
    rows = []

    for feat in features:
        if feat not in df.columns:
            continue
        for grp_name, mask in [("Control", ctrl_mask), ("Tinnitus", tin_mask)]:
            sub = df[mask][["age", feat]].dropna()
            r, p = spearmanr(sub["age"], sub[feat])
            rows.append({
                "feature": feat, "label": _feat_label(feat),
                "group": grp_name, "n": len(sub),
                "spearman_r": round(r, 4), "p_raw": p,
            })

    df_stats = pd.DataFrame(rows)
    _, p_fdr, _, _ = multipletests(df_stats["p_raw"].values, method="fdr_bh")
    df_stats["p_fdr"]  = p_fdr
    df_stats["stars"]  = df_stats["p_fdr"].apply(_stars)

    df_stats.to_csv(TABLES_DIR / "age_deviation_stats.csv", index=False)

    print(df_stats[["label", "group", "n", "spearman_r",
                    "p_raw", "p_fdr", "stars"]].to_string(index=False))

    sig = df_stats[df_stats["p_fdr"] < 0.05]
    print(f"\n  FDR-significant: {len(sig)}/{len(df_stats)} tests")
    return df_stats


# ── Analysis B: Age × Group interaction ───────────────────────────────────────

def analysis_b_interaction(df, features):
    print("\n── B. Age × Group OLS interaction ─────────────────────────────────")

    age_mean = df["age"].mean()
    rows = []

    for feat in features:
        if feat not in df.columns:
            continue
        sub = df[["age", "group", feat]].dropna().copy()
        sub["age_c"] = sub["age"] - age_mean
        sub.rename(columns={feat: "dev"}, inplace=True)

        try:
            fit = ols("dev ~ age_c * C(group)", data=sub).fit()
            # Interaction term key varies by statsmodels version
            inter_key = next(
                (k for k in fit.params.index if "age_c" in k and "group" in k),
                None
            )
            if inter_key:
                coef = fit.params[inter_key]
                p    = fit.pvalues[inter_key]
            else:
                coef, p = np.nan, np.nan

            rows.append({
                "feature": feat, "label": _feat_label(feat),
                "interaction_coef": round(coef, 5), "p_interaction": p,
            })
        except Exception as e:
            print(f"  OLS failed for {feat}: {e}")

    df_inter = pd.DataFrame(rows)
    valid    = df_inter["p_interaction"].notna()
    if valid.sum():
        _, p_fdr, _, _ = multipletests(df_inter.loc[valid, "p_interaction"],
                                        method="fdr_bh")
        df_inter.loc[valid, "p_fdr"] = p_fdr
        df_inter["stars"] = df_inter["p_fdr"].apply(_stars)

    df_inter.to_csv(TABLES_DIR / "age_interaction_stats.csv", index=False)
    print(df_inter[["label", "interaction_coef",
                    "p_interaction", "p_fdr", "stars"]].to_string(index=False))
    return df_inter


# ── Analysis C: Trajectory plots ──────────────────────────────────────────────

def analysis_c_trajectories(df, features, df_stats):
    print("\n── C. Trajectory plots ─────────────────────────────────────────────")

    n_feats = min(len(features), 6)
    ncols   = 3
    nrows   = int(np.ceil(n_feats / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(5.2 * ncols, 4.2 * nrows),
                              constrained_layout=True)
    axes_flat = np.array(axes).flatten() if n_feats > 1 else [axes]

    ctrl_mask = df["group"] == 0
    tin_mask  = df["group"] == 1

    for ax, feat in zip(axes_flat, features[:n_feats]):
        if feat not in df.columns:
            ax.set_visible(False)
            continue

        label = _feat_label(feat)

        for mask, color, grp_name in [
            (ctrl_mask, CTRL_COLOR, "Control"),
            (tin_mask,  TIN_COLOR,  "Tinnitus"),
        ]:
            sub  = df[mask][["age", feat]].dropna()
            ages = sub["age"].values
            vals = sub[feat].values

            ax.scatter(ages, vals, c=color, alpha=0.22, s=11, zorder=2)

            if len(ages) > 10:
                sm = lowess(vals, ages, frac=LOWESS_FRAC, return_sorted=True)
                ax.plot(sm[:, 0], sm[:, 1], color=color, lw=2.2,
                        label=grp_name, zorder=3)

        # Annotate Spearman r per group
        for grp_name, ypos, color in [
            ("Tinnitus", 0.97, TIN_COLOR),
            ("Control",  0.86, CTRL_COLOR),
        ]:
            row = df_stats[
                (df_stats["feature"] == feat) &
                (df_stats["group"]   == grp_name)
            ]
            if len(row):
                r  = row.iloc[0]["spearman_r"]
                st = row.iloc[0]["stars"]
                ax.text(0.97, ypos, f"{grp_name[0]}: $r_s$={r:+.2f} {st}",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=8, color=color,
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))

        ax.set_title(label, fontsize=8.5, style="italic")
        ax.set_xlabel("Age (years)", fontsize=8)
        ax.set_ylabel("Mahalanobis deviation", fontsize=8)
        _despine(ax)
        if ax is axes_flat[0]:
            ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in axes_flat[n_feats:]:
        ax.set_visible(False)

    fig.suptitle(
        "Age vs normative deviation — top SHAP features\n"
        "(LOWESS fit; $r_s$ = Spearman, FDR-corrected)",
        fontsize=10, style="italic")

    fpath = FIGURES_DIR / "age_deviation_trajectories.pdf"
    fig.savefig(fpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved → {fpath}")


# ── Analysis D: Global mean deviation vs age ──────────────────────────────────

def analysis_d_global(df):
    print("\n── D. Global mean deviation vs age ────────────────────────────────")

    skip = {"subject_id", "group", "site", "age", "PTA4_HF", "Unnamed: 0"}
    feat_cols = [c for c in df.columns if c not in skip]

    df = df.copy()
    df["mean_dev"] = df[feat_cols].mean(axis=1)

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)

    ctrl_mask = df["group"] == 0
    tin_mask  = df["group"] == 1

    y_pos = 0.97
    for mask, color, grp_name in [
        (ctrl_mask, CTRL_COLOR, "Control"),
        (tin_mask,  TIN_COLOR,  "Tinnitus"),
    ]:
        sub  = df[mask][["age", "mean_dev"]].dropna()
        ages = sub["age"].values
        vals = sub["mean_dev"].values

        ax.scatter(ages, vals, c=color, alpha=0.22, s=12)

        if len(ages) > 10:
            sm = lowess(vals, ages, frac=LOWESS_FRAC, return_sorted=True)
            ax.plot(sm[:, 0], sm[:, 1], color=color, lw=2.5, label=grp_name)

        r, p = spearmanr(ages, vals)
        print(f"  {grp_name}: n={len(sub)}, r_s={r:+.3f}, p={p:.4f}, {_stars(p)}")

        ax.text(0.97, y_pos,
                f"{grp_name}: $r_s$={r:+.2f}, $p$={p:.3f} {_stars(p)}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, color=color,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
        y_pos -= 0.11

    ax.set_xlabel("Age (years)", fontsize=10)
    ax.set_ylabel("Mean Mahalanobis deviation\n(all 680 features)", fontsize=10)
    ax.set_title("Global mean deviation vs age", fontsize=10, style="italic")
    ax.legend(frameon=False, fontsize=9)
    _despine(ax)

    fpath = FIGURES_DIR / "age_deviation_global.pdf"
    fig.savefig(fpath, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved → {fpath}")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("32_age_deviation_analysis.py")
    print("=" * 65)

    print("\nLoading data …")
    df       = load_data()
    features = load_top_shap(N_TOP)

    df_stats = analysis_a_spearman(df, features)
    df_inter = analysis_b_interaction(df, features)
    analysis_c_trajectories(df, features, df_stats)
    analysis_d_global(df)

    print(f"\n✓ Done — outputs in {RESULTS_DIR}")
