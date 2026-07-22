"""
Normative aging trajectories for top SHAP features.

For each of the top-6 SHAP-ranked features, overlays raw harmonised feature
values (controls in blue, tinnitus in gold) on top of the normative percentile
bands (5th / 25th / 50th / 75th / 95th) derived from the BLR centile predictions.

The centile predictions (centiles_train.csv) give the model-predicted centile
boundary in the original feature space at each control subject's age.  Sorting
controls by age and LOWESS-smoothing these predictions gives a continuous
normative trajectory band.

Reference: Tabbal et al., npj Parkinson's Disease 2025, Fig. 2.

Saves:
  results/figures/28_normative_trajectories/trajectories_top6.pdf   (6-panel)
  results/figures/28_normative_trajectories/trajectory_{feature}.pdf (per-feature)

Run from src/:  python 28_normative_trajectories.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.nonparametric.smoothers_lowess import lowess

# ── Config ────────────────────────────────────────────────────────────────────

TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
MODELS_DIR  = TINNORM_DIR / "models" / "preproc_2" / "source"
HARM_DIR    = TINNORM_DIR / "harmonized" / "preproc_2" / "source"
MASTER_CSV  = Path("../material/master_clean.csv")
RESULTS_DIR = TINNORM_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures" / "28_normative_trajectories"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CTRL_COLOR   = "#1f77b4"
TIN_COLOR    = "#d62728"
BAND_COLORS  = {
    "p95_05": "#DDDDDD",  # outermost shaded region
    "p75_25": "#BBBBBB",  # inner shaded region
    "p50":    "#555555",  # normative median
}
LOWESS_FRAC  = 0.4   # smoothing fraction for normative centile lines

# Top 6 SHAP features (from shap_mean_abs.csv); first 3 are Mahalanobis features
# that correspond to modality-level aggregation; we use the underlying Z-scores:
# parsorbitalis-rh × alpha_1/theta/alpha_0 → regional_pli features
# The harmonized raw feature column and centile column use the same name.
TOP_FEATURES = [
    # (modality_dir,   harmonized_prefix, feature_col,                   display_label)
    ("regional_pli", "regional_pli", "parsorbitalis-rh_alpha_1_pli", "Parsorbitalis RH α₁ PLI"),
    ("regional_pli", "regional_pli", "parsorbitalis-rh_theta_pli",   "Parsorbitalis RH θ PLI"),
    ("regional_pli", "regional_pli", "parsorbitalis-rh_alpha_0_pli", "Parsorbitalis RH α₀ PLI"),
    ("power",        "power",        "parsorbitalis-rh_alpha_1",     "Parsorbitalis RH α₁ power"),
    ("power",        "power",        "parsorbitalis-rh_theta",       "Parsorbitalis RH θ power"),
    ("regional_pli", "regional_pli", "superiorfrontal-rh_theta_pli", "Superior frontal RH θ PLI"),
]


# ── Data loading ──────────────────────────────────────────────────────────────

def load_centiles(modality: str) -> pd.DataFrame:
    """
    Load centiles_train.csv.  Returns a DataFrame with columns:
        ['centile', 'subject_id', <feature_cols>]
    where centile is one of [0.05, 0.25, 0.50, 0.75, 0.95].
    """
    path = MODELS_DIR / modality / "full_model" / "results" / "centiles_train.csv"
    df   = pd.read_csv(path)

    # Normalise column names produced by PCNtoolkit
    if "observations" in df.columns:
        df.drop(columns=["observations"], inplace=True)
    if "subject_ids" in df.columns:
        df.rename(columns={"subject_ids": "subject_id"}, inplace=True)
    if "centile" not in df.columns:
        # centile column may be named differently — inspect
        cand = [c for c in df.columns if "centile" in c.lower()]
        if cand:
            df.rename(columns={cand[0]: "centile"}, inplace=True)

    return df


def load_harmonized(modality_prefix: str) -> pd.DataFrame:
    """Load harmonized feature CSV with all 544 subjects and metadata."""
    path = HARM_DIR / f"{modality_prefix}_hm.csv"
    return pd.read_csv(path)


def get_centile_bands(df_centiles: pd.DataFrame, df_master: pd.DataFrame,
                      feat_col: str) -> pd.DataFrame:
    """
    For a given feature, extract the 5 centile boundaries per subject and merge
    with age.  Returns a sorted DataFrame with columns [age, p05, p25, p50, p75, p95].
    """
    if feat_col not in df_centiles.columns:
        return None

    centile_map = {0.05: "p05", 0.25: "p25", 0.50: "p50", 0.75: "p75", 0.95: "p95"}

    df_sub  = df_centiles[["subject_id", "centile", feat_col]].copy()
    df_wide = (df_sub
               .pivot_table(index="subject_id", columns="centile", values=feat_col)
               .rename(columns=centile_map)
               .reset_index())

    # Merge age
    if df_master is not None and "subject_id" in df_master.columns:
        df_wide = df_wide.merge(df_master[["subject_id", "age"]], on="subject_id", how="left")
    else:
        df_wide["age"] = np.nan

    df_wide.sort_values("age", inplace=True)
    return df_wide


def smooth_band(ages: np.ndarray, vals: np.ndarray, frac: float = LOWESS_FRAC
                ) -> tuple[np.ndarray, np.ndarray]:
    """LOWESS-smooth a centile band.  Returns (sorted_ages, smoothed_vals)."""
    mask = ~np.isnan(ages) & ~np.isnan(vals)
    if mask.sum() < 5:
        return ages[mask], vals[mask]
    sm = lowess(vals[mask], ages[mask], frac=frac, return_sorted=True)
    return sm[:, 0], sm[:, 1]


# ── Plotting ──────────────────────────────────────────────────────────────────

def _smart_ylim(harm_df: pd.DataFrame, feat_col: str,
                centile_df: pd.DataFrame = None) -> tuple:
    """Return y-limits clipped to 2nd–98th percentile of feature values."""
    vals = harm_df[feat_col].dropna().values
    if len(vals) < 5:
        return None, None
    lo, hi = np.nanpercentile(vals, [2, 98])
    if centile_df is not None:
        for p in ["p05", "p95"]:
            if p in centile_df.columns:
                pv = centile_df[p].dropna().values
                if len(pv):
                    lo = min(lo, np.nanpercentile(pv, 5))
                    hi = max(hi, np.nanpercentile(pv, 95))
    margin = (hi - lo) * 0.10
    return lo - margin, hi + margin


def plot_trajectory(ax, feat_col: str, display_label: str,
                    centile_df: pd.DataFrame, harm_df: pd.DataFrame,
                    master: pd.DataFrame):
    """Draw one trajectory panel on the given Axes."""
    if centile_df is None or feat_col not in harm_df.columns:
        ax.text(0.5, 0.5, f"Data not found:\n{feat_col}",
                transform=ax.transAxes, ha="center", va="center", fontsize=9)
        ax.set_title(display_label, fontsize=9, fontweight="bold")
        return

    ages  = centile_df["age"].values
    pcols = ["p05", "p25", "p50", "p75", "p95"]
    available = [c for c in pcols if c in centile_df.columns]

    # Centile lines (dashed intervals, no fill)
    for pct, lw, ls, alpha, color in [
        ("p05", 1.4, (0, (5, 3)), 0.70, "#AAAAAA"),   # outer dashed
        ("p95", 1.4, (0, (5, 3)), 0.70, "#AAAAAA"),
        ("p25", 1.8, (0, (3, 2)), 0.90, "#555555"),   # inner dashed
        ("p75", 1.8, (0, (3, 2)), 0.90, "#555555"),
    ]:
        if pct in available:
            a_s, s_s = smooth_band(ages, centile_df[pct].values)
            ax.plot(a_s, s_s, color=color, linewidth=lw,
                    linestyle=ls, alpha=alpha, zorder=2)

    if "p50" in available:
        a50, s50 = smooth_band(ages, centile_df["p50"].values)
        ax.plot(a50, s50, color="#2C2C2C", linewidth=2.0, zorder=3,
                solid_capstyle="round")

    # Raw subject dots
    if "age" in harm_df.columns and "group" in harm_df.columns:
        for grp_val, color, s, alpha, zorder in [
            (0, CTRL_COLOR, 18, 0.55, 5),
            (1, TIN_COLOR,  24, 0.82, 6),
        ]:
            df_g = harm_df[harm_df["group"] == grp_val].dropna(
                subset=["age", feat_col])
            ax.scatter(df_g["age"], df_g[feat_col],
                       color=color, alpha=alpha, s=s,
                       zorder=zorder, edgecolors="white", linewidths=0.25)

    # Smart y-limits
    ylo, yhi = _smart_ylim(harm_df, feat_col, centile_df)
    if ylo is not None:
        ax.set_ylim(ylo, yhi)

    # Age x-limits
    all_ages = harm_df["age"].dropna().values
    if len(all_ages):
        ax.set_xlim(all_ages.min() - 1, all_ages.max() + 1)

    # Style
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.yaxis.grid(True, color="#F0F0F0", linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=3, labelsize=8.5, color="#888888")

    ax.set_xlabel("Age (years)", fontsize=9, color="#444444")
    ax.set_ylabel("Feature value", fontsize=9, color="#444444")
    ax.set_title(display_label, fontsize=9.5, fontweight="bold", pad=6,
                 color="#222222")

    pass


def main():
    master = None
    if MASTER_CSV.exists():
        master = pd.read_csv(MASTER_CSV)
        if "subject_id" not in master.columns and "Subject" in master.columns:
            master.rename(columns={"Subject": "subject_id"}, inplace=True)

    centile_cache = {}
    harm_cache    = {}

    for mod_dir, harm_prefix, feat_col, _ in TOP_FEATURES:
        if mod_dir not in centile_cache:
            print(f"  Loading centiles for {mod_dir}…")
            centile_cache[mod_dir] = load_centiles(mod_dir)
        if harm_prefix not in harm_cache:
            print(f"  Loading harmonized for {harm_prefix}…")
            harm_cache[harm_prefix] = load_harmonized(harm_prefix)

    # ── 6-panel FacetGrid-style combined figure ───────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5),
                             gridspec_kw={"hspace": 0.42, "wspace": 0.30})
    fig.patch.set_facecolor("white")
    axes_flat = axes.flatten()

    for idx, (ax, (mod_dir, harm_prefix, feat_col, display_label)) in \
            enumerate(zip(axes_flat, TOP_FEATURES)):

        df_centiles = centile_cache[mod_dir]
        harm_df     = harm_cache[harm_prefix].copy()

        band_df = get_centile_bands(df_centiles, master, feat_col)
        if master is not None and "age" not in harm_df.columns:
            harm_df = harm_df.merge(
                master[["subject_id", "age"]], on="subject_id", how="left")

        # Legend only in first panel
        plot_trajectory(ax, feat_col, display_label, band_df, harm_df, master,
                        )

    out_combined = FIGURES_DIR / "trajectories_top6.pdf"
    fig.savefig(out_combined, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"\n  Saved: {out_combined.name}")

    # ── Individual per-feature figures ────────────────────────────────────────
    for mod_dir, harm_prefix, feat_col, display_label in TOP_FEATURES:
        fig_s, ax_s = plt.subplots(figsize=(6.5, 4.8))
        fig_s.patch.set_facecolor("white")
        df_centiles = centile_cache[mod_dir]
        harm_df     = harm_cache[harm_prefix].copy()

        band_df = get_centile_bands(df_centiles, master, feat_col)
        if master is not None and "age" not in harm_df.columns:
            harm_df = harm_df.merge(
                master[["subject_id", "age"]], on="subject_id", how="left")

        plot_trajectory(ax_s, feat_col, display_label, band_df, harm_df, master,
                        )

        safe_name = feat_col.replace("/", "_").replace(" ", "_")
        out_s = FIGURES_DIR / f"trajectory_{safe_name}.pdf"
        fig_s.savefig(out_s, bbox_inches="tight", dpi=150)
        plt.close(fig_s)
        print(f"  Saved: {out_s.name}")

    print("\nDone — normative trajectories saved to", FIGURES_DIR)


if __name__ == "__main__":
    main()
