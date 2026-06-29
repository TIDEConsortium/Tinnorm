"""
Network-level and lateralization analyses of spatial EEG deviation patterns.

Two analyses:

A. Yeo-7 network aggregation
   - Load diffusive_mm features for preproc=2, space=source, conn_mode=coh
   - Map each aparc ROI to its Yeo-7 network using a hardcoded name→network dict
   - For each network: mean deviation per subject, then group-level mean ± SE
   - Plots: (a) radar/spider chart, (b) grouped bar chart with individual dots,
            (c) Mann-Whitney U with FDR correction

B. Lateralization index (LI)
   - Auditory ROIs: transversetemporal, superiortemporal, supramarginal, insula
   - LI = (LH_score - RH_score) / (LH_score + RH_score + 1e-8)
   - Plots: (a) half-violin + strip by group, (b) Mann-Whitney with FDR,
            (c) scatter LH vs RH per subject colored by group

Saves tables to TINNORM_DIR/results/tables/
Saves figures to TINNORM_DIR/results/figures/

Run from src/:  python 19_network_lateralization.py
"""

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path
from math import pi

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, sem
from statsmodels.stats.multitest import multipletests

# ── Config ────────────────────────────────────────────────────────────────────

TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
RESULTS_DIR = TINNORM_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures" / "19_network_lateralization"
TABLES_DIR  = RESULTS_DIR / "tables"

PREPROC   = 2
SPACE     = "source"
CONN_MODE = "pli"   # best-performing connectivity measure

CTRL_COLOR   = "#1f77b4"
TIN_COLOR    = "#C99700"
CHANCE_COLOR = "#7f8c8d"

# ── Yeo-7 ROI → network mapping ───────────────────────────────────────────────

ROI_TO_NETWORK = {
    "bankssts":               "VAN",
    "caudalanteriorcingulate": "DMN",
    "caudalmiddlefrontal":    "DAN",
    "cuneus":                 "VIS",
    "entorhinal":             "DMN",
    "frontalpole":            "DMN",
    "fusiform":               "VAN",
    "inferiorparietal":       "VAN",
    "inferiortemporal":       "VIS",
    "insula":                 "VAN",
    "isthmuscingulate":       "DMN",
    "lateraloccipital":       "VIS",
    "lateralorbitofrontal":   "FPN",
    "lingual":                "VIS",
    "medialorbitofrontal":    "DMN",
    "middletemporal":         "VAN",
    "paracentral":            "SMN",
    "parahippocampal":        "DMN",
    "parsopercularis":        "FPN",
    "parsorbitalis":          "FPN",
    "parstriangularis":       "FPN",
    "pericalcarine":          "VIS",
    "postcentral":            "SMN",
    "posteriorcingulate":     "DMN",
    "precentral":             "SMN",
    "precuneus":              "DMN",
    "rostralanteriorcingulate": "DMN",
    "rostralmiddlefrontal":   "FPN",
    "superiorfrontal":        "FPN",
    "superiorparietal":       "DAN",
    "superiortemporal":       "SMN",
    "supramarginal":          "VAN",
    "temporalpole":           "DMN",
    "transversetemporal":     "SMN",
}

NETWORKS = ["VIS", "SMN", "DAN", "VAN", "FPN", "DMN"]

AUDITORY_ROIS = ["transversetemporal", "superiortemporal", "supramarginal", "insula"]


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_data():
    """Load diffusive_mm CSV and master, return merged DataFrame."""
    csv_path = TINNORM_DIR / "diffusive_mm" / f"{SPACE}_preproc_{PREPROC}_{CONN_MODE}.csv"
    if not csv_path.exists():
        print(f"ERROR: CSV not found: {csv_path}")
        sys.exit(1)

    master_path = Path("../material/master_clean.csv")
    if not master_path.exists():
        print(f"ERROR: master file not found: {master_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    df.rename(columns={"subject_ids": "subject_id"}, inplace=True)
    df_master = pd.read_csv(master_path)
    df_master["subject_id"] = df_master["subject_id"].astype(str)
    df["subject_id"] = df["subject_id"].astype(str)

    df = df.merge(df_master[["subject_id", "site"]], on="subject_id", how="left")
    df.rename(columns={"site": "SITE"}, inplace=True)
    df.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")

    print(f"  Loaded: {len(df)} subjects  |  groups: {dict(df['group'].value_counts())}")
    return df


# ── Identify ROI columns ──────────────────────────────────────────────────────

def _get_roi_columns(df):
    """Return list of columns that are ROI scores (e.g. 'bankssts-lh')."""
    skip = {"group", "SITE", "subject_id", "age", "sex",
            "PTA4_mean", "PTA4_HF", "thi_score", "THI", "TFI"}
    roi_cols = [c for c in df.columns if c not in skip
                and ("-lh" in c or "-rh" in c)]
    return roi_cols


# ── Network aggregation ───────────────────────────────────────────────────────

def _compute_network_scores(df, roi_cols):
    """
    For each subject: compute mean deviation per Yeo-7 network.
    Returns DataFrame indexed by subjects with columns = network names.
    """
    net_scores = {}
    for net in NETWORKS:
        # collect all ROI columns belonging to this network (both hemispheres)
        net_cols = []
        for col in roi_cols:
            # col is like "bankssts-lh" or "bankssts-rh"
            roi_name = col.rsplit("-", 1)[0]
            if ROI_TO_NETWORK.get(roi_name) == net:
                net_cols.append(col)
        if net_cols:
            net_scores[net] = df[net_cols].mean(axis=1).values
        else:
            net_scores[net] = np.zeros(len(df))

    df_net = pd.DataFrame(net_scores, index=df.index)
    df_net["group"] = df["group"].values
    df_net["SITE"]  = df["SITE"].values
    return df_net


# ── Plot A(a): Radar / spider chart ──────────────────────────────────────────

def plot_network_radar(df_net, save_dir=FIGURES_DIR):
    """Radar plot: 6 spokes, two filled polygons (ctrl=blue, tin=gold)."""
    nets = NETWORKS
    n    = len(nets)
    # Simple evenly-spaced angles; set_theta_offset / set_theta_direction
    # handle the rotation so angles must NOT have the offset pre-baked in.
    angles        = np.linspace(0, 2 * pi, n, endpoint=False).tolist()
    angles_closed = angles + [angles[0]]

    ctrl_mean = df_net[df_net["group"] == 0][nets].mean().values
    tin_mean  = df_net[df_net["group"] == 1][nets].mean().values

    ctrl_closed = np.append(ctrl_mean, ctrl_mean[0])
    tin_closed  = np.append(tin_mean,  tin_mean[0])

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection="polar"),
                            facecolor="white")
    ax.set_facecolor("white")
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    ax.plot(angles_closed, ctrl_closed, color=CTRL_COLOR, lw=2.5, label="Control")
    ax.fill(angles_closed, ctrl_closed, color=CTRL_COLOR, alpha=0.2)
    ax.plot(angles_closed, tin_closed, color=TIN_COLOR, lw=2.5, label="Tinnitus")
    ax.fill(angles_closed, tin_closed, color=TIN_COLOR, alpha=0.2)

    ax.set_xticks(angles)
    ax.set_xticklabels(nets, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", pad=10)
    ax.spines["polar"].set_color("#cccccc")
    ax.grid(color="#dddddd", linestyle="--", linewidth=0.8)

    ax.set_title("Yeo-7 network deviation\n(mean diffusive score)", style="italic",
                 fontsize=11, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), frameon=False, fontsize=10)

    fpath = save_dir / "network_radar.pdf"
    fig.savefig(fpath, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved → {fpath}")


# ── Plot A(b/c): Grouped bar chart with individual dots + stats ───────────────

def plot_network_bar(df_net, save_dir=FIGURES_DIR, tables_dir=TABLES_DIR):
    """Grouped bar chart: x=network, two bars (ctrl/tin), dots, MWU FDR-corrected."""
    nets = NETWORKS
    df_ctrl = df_net[df_net["group"] == 0][nets]
    df_tin  = df_net[df_net["group"] == 1][nets]

    ctrl_means = df_ctrl.mean()
    ctrl_se    = df_ctrl.sem()
    tin_means  = df_tin.mean()
    tin_se     = df_tin.sem()

    # Mann-Whitney U test per network, then FDR
    p_vals = []
    for net in nets:
        _, p = mannwhitneyu(df_ctrl[net].dropna(), df_tin[net].dropna(),
                            alternative="two-sided")
        p_vals.append(p)
    _, p_fdr, _, _ = multipletests(p_vals, method="fdr_bh")

    # Save stats table
    df_stats = pd.DataFrame({
        "network": nets,
        "ctrl_mean": ctrl_means.values,
        "ctrl_se":   ctrl_se.values,
        "tin_mean":  tin_means.values,
        "tin_se":    tin_se.values,
        "p_mwu":     p_vals,
        "p_fdr":     p_fdr,
    })
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_stats.to_csv(tables_dir / "network_stats.csv", index=False)
    print(f"  Saved → {tables_dir / 'network_stats.csv'}")

    # Plot
    sns.set_style("white")
    x = np.arange(len(nets))
    width = 0.35
    jitter = 0.06

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)

    bars_ctrl = ax.bar(x - width / 2, ctrl_means, width, color=CTRL_COLOR,
                       alpha=0.85, edgecolor="white", label="Control", yerr=ctrl_se,
                       capsize=4, error_kw=dict(lw=1.5, capthick=1.5))
    bars_tin  = ax.bar(x + width / 2, tin_means, width, color=TIN_COLOR,
                       alpha=0.85, edgecolor="white", label="Tinnitus", yerr=tin_se,
                       capsize=4, error_kw=dict(lw=1.5, capthick=1.5))

    # Individual subject dots
    rng = np.random.default_rng(42)
    for i, net in enumerate(nets):
        ctrl_vals = df_ctrl[net].dropna().values
        tin_vals  = df_tin[net].dropna().values
        ax.scatter(rng.uniform(i - width / 2 - jitter, i - width / 2 + jitter, len(ctrl_vals)),
                   ctrl_vals, color=CTRL_COLOR, alpha=0.3, s=3, zorder=3)
        ax.scatter(rng.uniform(i + width / 2 - jitter, i + width / 2 + jitter, len(tin_vals)),
                   tin_vals, color=TIN_COLOR, alpha=0.3, s=3, zorder=3)

    # Chance line
    ax.axhline(0, color=CHANCE_COLOR, linestyle="--", lw=1.2, label="Chance (0)")

    # Significance annotations
    y_max = max(tin_means.values.max(), ctrl_means.values.max())
    y_range = y_max - min(df_net[nets].min().min(), 0)
    offset = y_range * 0.05

    for i, (net, p) in enumerate(zip(nets, p_fdr)):
        stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        y_ann = max(ctrl_means[net] + ctrl_se[net], tin_means[net] + tin_se[net]) + offset
        ax.text(x[i], y_ann, stars, ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(nets, fontsize=11)
    ax.set_xlabel("Yeo-7 Network", fontsize=11)
    ax.set_ylabel("Mean deviation score", fontsize=11)
    ax.set_title("Network-level EEG deviation: Controls vs Tinnitus\n(FDR-corrected Mann-Whitney U)",
                 style="italic", fontsize=11)
    ax.legend(frameon=False, fontsize=10)
    sns.despine(ax=ax)

    fpath = save_dir / "network_bar.pdf"
    fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {fpath}")

    return df_stats


# ── Compute lateralization index ──────────────────────────────────────────────

def _compute_lateralization(df, roi_cols):
    """
    For each auditory ROI, compute LI = (LH - RH) / (LH + RH + 1e-8).
    Returns DataFrame with columns = LI per ROI, plus group and SITE.
    """
    li_data = {}
    for roi in AUDITORY_ROIS:
        lh_col = f"{roi}-lh"
        rh_col = f"{roi}-rh"
        if lh_col in df.columns and rh_col in df.columns:
            lh = df[lh_col].values
            rh = df[rh_col].values
            li_data[roi] = (lh - rh) / (np.abs(lh) + np.abs(rh) + 1e-8)
        else:
            li_data[roi] = np.zeros(len(df))
            print(f"  WARNING: {lh_col} or {rh_col} not found in features.")

    df_li = pd.DataFrame(li_data, index=df.index)
    df_li["group"] = df["group"].values
    df_li["SITE"]  = df["SITE"].values
    return df_li


# ── Plot B(a/b): Half-violin + strip of LI per auditory ROI ──────────────────

def plot_lateralization_violin(df_li, save_dir=FIGURES_DIR, tables_dir=TABLES_DIR):
    """2×2 grid of half-violin + strip plots of LI, split by group. FDR-corrected MWU."""
    auditory_rois = [r for r in AUDITORY_ROIS if r in df_li.columns]
    if not auditory_rois:
        print("  No auditory ROI LI columns found — skipping violin plot.")
        return

    # Mann-Whitney U + FDR across ROIs
    p_vals = []
    for roi in auditory_rois:
        ctrl_vals = df_li[df_li["group"] == 0][roi].dropna()
        tin_vals  = df_li[df_li["group"] == 1][roi].dropna()
        if len(ctrl_vals) >= 5 and len(tin_vals) >= 5:
            _, p = mannwhitneyu(ctrl_vals, tin_vals, alternative="two-sided")
        else:
            p = 1.0
        p_vals.append(p)
    _, p_fdr, _, _ = multipletests(p_vals, method="fdr_bh")

    # Stats table
    rows_stats = []
    for roi, p_raw, p_adj in zip(auditory_rois, p_vals, p_fdr):
        ctrl_vals = df_li[df_li["group"] == 0][roi].dropna()
        tin_vals  = df_li[df_li["group"] == 1][roi].dropna()
        rows_stats.append({
            "roi": roi,
            "ctrl_mean_li": ctrl_vals.mean(),
            "tin_mean_li":  tin_vals.mean(),
            "p_mwu": p_raw,
            "p_fdr": p_adj,
        })
    df_stats = pd.DataFrame(rows_stats)
    tables_dir.mkdir(parents=True, exist_ok=True)
    df_stats.to_csv(tables_dir / "lateralization_stats.csv", index=False)
    print(f"  Saved → {tables_dir / 'lateralization_stats.csv'}")

    nrows = 2
    ncols = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 8), constrained_layout=True)
    axes_flat = axes.flatten()

    for ax_idx, (roi, p_adj) in enumerate(zip(auditory_rois, p_fdr)):
        ax = axes_flat[ax_idx]
        df_plot = df_li[["group", roi]].copy()
        df_plot["Group"] = df_plot["group"].map({0: "Control", 1: "Tinnitus"})

        sns.violinplot(data=df_plot, x="Group", y=roi,
                       palette={"Control": CTRL_COLOR, "Tinnitus": TIN_COLOR},
                       inner=None, alpha=0.5, ax=ax, cut=0)
        sns.stripplot(data=df_plot, x="Group", y=roi,
                      palette={"Control": CTRL_COLOR, "Tinnitus": TIN_COLOR},
                      alpha=0.5, size=3, jitter=True, ax=ax)

        ax.axhline(0, color=CHANCE_COLOR, linestyle="--", lw=1)

        stars = "***" if p_adj < 0.001 else "**" if p_adj < 0.01 else "*" if p_adj < 0.05 else "ns"
        y_top = df_plot[roi].quantile(0.99)
        ax.text(0.5, 1.02, f"FDR p={p_adj:.3f} {stars}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=9, style="italic")

        ax.set_title(roi, fontsize=11, style="italic")
        ax.set_xlabel("")
        ax.set_ylabel("Lateralization Index (LI)", fontsize=9)
        sns.despine(ax=ax)

    for ax in axes_flat[len(auditory_rois):]:
        ax.set_visible(False)

    fig.suptitle("Auditory ROI Lateralization Index by Group  (FDR-corrected)",
                 style="italic", fontsize=12)

    fpath = save_dir / "lateralization_violin.pdf"
    fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {fpath}")


# ── Plot B(c): Scatter LH vs RH deviation per ROI ────────────────────────────

def plot_lateralization_scatter(df, roi_cols, save_dir=FIGURES_DIR):
    """LH deviation vs RH deviation per subject, colored by group, one panel per ROI."""
    auditory_rois = [r for r in AUDITORY_ROIS
                     if f"{r}-lh" in df.columns and f"{r}-rh" in df.columns]
    if not auditory_rois:
        print("  No auditory ROI columns for scatter — skipping.")
        return

    nrows = 2
    ncols = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 9), constrained_layout=True)
    axes_flat = axes.flatten()

    for ax_idx, roi in enumerate(auditory_rois):
        ax = axes_flat[ax_idx]
        lh_col = f"{roi}-lh"
        rh_col = f"{roi}-rh"

        df_ctrl = df[df["group"] == 0][[lh_col, rh_col]].dropna()
        df_tin  = df[df["group"] == 1][[lh_col, rh_col]].dropna()

        ax.scatter(df_ctrl[lh_col], df_ctrl[rh_col],
                   color=CTRL_COLOR, alpha=0.55, s=18, label="Control")
        ax.scatter(df_tin[lh_col], df_tin[rh_col],
                   color=TIN_COLOR, alpha=0.55, s=18, label="Tinnitus")

        # Identity line
        all_vals = pd.concat([df[[lh_col, rh_col]]]).values.flatten()
        vmin, vmax = np.nanmin(all_vals), np.nanmax(all_vals)
        ax.plot([vmin, vmax], [vmin, vmax], "--", color=CHANCE_COLOR, lw=1.2,
                label="Identity")

        ax.set_xlabel(f"{roi} LH deviation", fontsize=9)
        ax.set_ylabel(f"{roi} RH deviation", fontsize=9)
        ax.set_title(roi, fontsize=11, style="italic")
        ax.legend(frameon=False, fontsize="small")
        sns.despine(ax=ax)

    for ax in axes_flat[len(auditory_rois):]:
        ax.set_visible(False)

    fig.suptitle("LH vs RH deviation per auditory ROI", style="italic", fontsize=12)

    fpath = save_dir / "lateralization_scatter.pdf"
    fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {fpath}")


# ── Plot C: Parsorbitalis band-specific LI (theta + alpha-1) ─────────────────

def plot_parsorbitalis_li(save_dir=FIGURES_DIR):
    """
    Band-resolved lateralisation index for parsorbitalis at theta and alpha-1.
    Loads the band-resolved diffusive-MM PLI CSV (not the band-averaged one).
    Two-panel figure: left = theta, right = alpha-1.
    Violin + strip per group, FDR-corrected MWU across the two bands.
    → figures/19_network_lateralization/parsorbitalis_li.pdf
    """
    csv_path = TINNORM_DIR / "diffusive_mm" / f"{SPACE}_preproc_{PREPROC}_{CONN_MODE}_bands.csv"
    if not csv_path.exists():
        print(f"  Missing {csv_path} — skipping parsorbitalis LI plot.")
        return

    df = pd.read_csv(csv_path)
    df.rename(columns={"subject_ids": "subject_id"}, inplace=True)

    BANDS = [
        ("theta",   "parsorbitalis-lh_theta",   "parsorbitalis-rh_theta",   r"$\theta$"),
        ("alpha_1", "parsorbitalis-lh_alpha_1",  "parsorbitalis-rh_alpha_1", r"$\alpha_1$"),
    ]

    # Compute LI per band and run MWU
    li_arrays, p_raws = [], []
    for band_key, lh_col, rh_col, _ in BANDS:
        if lh_col not in df.columns or rh_col not in df.columns:
            print(f"  Missing columns {lh_col}/{rh_col} — skipping.")
            return
        lh_v = df[lh_col].values.astype(float)
        rh_v = df[rh_col].values.astype(float)
        li   = (lh_v - rh_v) / (np.abs(lh_v) + np.abs(rh_v) + 1e-8)
        li_arrays.append(li)
        ctrl_li = li[df["group"].values == 0]
        tin_li  = li[df["group"].values == 1]
        _, p = mannwhitneyu(ctrl_li, tin_li, alternative="two-sided")
        p_raws.append(p)

    _, p_fdr, _, _ = multipletests(p_raws, method="fdr_bh")

    fig, axes = plt.subplots(1, 2, figsize=(7, 4.5), constrained_layout=True)

    for ax, (band_key, lh_col, rh_col, band_label), li, pf in \
            zip(axes, BANDS, li_arrays, p_fdr):

        ctrl_li = li[df["group"].values == 0]
        tin_li  = li[df["group"].values == 1]

        df_plot = pd.DataFrame({
            "LI":    np.concatenate([ctrl_li, tin_li]),
            "Group": ["Control"] * len(ctrl_li) + ["Tinnitus"] * len(tin_li),
        })

        palette = {"Control": CTRL_COLOR, "Tinnitus": TIN_COLOR}
        sns.violinplot(data=df_plot, x="Group", y="LI",
                       palette=palette, inner=None, alpha=0.45, ax=ax, cut=0)
        sns.stripplot(data=df_plot, x="Group", y="LI",
                      palette=palette, alpha=0.45, size=3, jitter=True, ax=ax)

        ax.axhline(0, color=CHANCE_COLOR, linestyle="--", lw=1.1)

        # Annotate group means
        for i, (vals, grp) in enumerate([(ctrl_li, "Control"), (tin_li, "Tinnitus")]):
            ax.plot(i, vals.mean(), "D", color="white", markeredgecolor="black",
                    markersize=7, zorder=5)

        stars = ("***" if pf < 0.001 else "**" if pf < 0.01
                 else "*" if pf < 0.05 else "ns")
        ax.set_title(f"Parsorbitalis  {band_label}", fontsize=10, style="italic", pad=4)
        ax.text(0.5, 1.01,
                f"LI$_{{\\rm ctrl}}$={ctrl_li.mean():+.3f}  "
                f"LI$_{{\\rm tin}}$={tin_li.mean():+.3f}\n"
                f"$p_{{\\rm FDR}}$={pf:.2e}  {stars}",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5, style="italic")
        ax.set_xlabel("")
        ax.set_ylabel("Lateralisation Index (LI)", fontsize=9)
        sns.despine(ax=ax)

        print(f"  {band_key}: LI_ctrl={ctrl_li.mean():+.3f}  "
              f"LI_tin={tin_li.mean():+.3f}  p_FDR={pf:.3e}")

    fig.suptitle(r"Parsorbitalis band-specific LI  (LI $>$ 0: left-dominant, LI $<$ 0: right-dominant)",
                 fontsize=9, style="italic")

    fpath = save_dir / "parsorbitalis_li.pdf"
    fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {fpath}")


# ── Combined lateralisation figure (panels f + g merged) ─────────────────────

def plot_lateralization_combined(df_li, save_dir=FIGURES_DIR):
    """
    Single-row figure merging the old panels f and g:
      cols 1-2 : Parsorbitalis LI  (θ, α₁)  — light-lavender background (FPN)
      cols 3-6 : Auditory ROI LI   (4 ROIs)
    Box + strip, FDR-corrected stars, shared y-axis, clean spines.
    → figures/19_network_lateralization/lateralization_combined.pdf
    """
    CTRL_C   = "#1f77b4"
    TIN_C    = "#d62728"
    PARSO_BG = "#F5EEF8"      # very light lavender → marks FPN / parsorbitalis
    ZERO_COL = "#9E9E9E"
    palette  = {"Control": CTRL_C, "Tinnitus": TIN_C}

    # ── Load parsorbitalis band-resolved data ──────────────────────────────────
    csv_path = (TINNORM_DIR / "diffusive_mm"
                / f"{SPACE}_preproc_{PREPROC}_{CONN_MODE}_bands.csv")
    if not csv_path.exists():
        print(f"  Missing {csv_path} — skipping combined plot.")
        return
    df_bands = pd.read_csv(csv_path)
    df_bands.rename(columns={"subject_ids": "subject_id"}, inplace=True)
    grp_bands = df_bands["group"].values

    PARSO_BANDS = [
        ("parsorbitalis-lh_theta",   "parsorbitalis-rh_theta",   r"Parsorbitalis · $\theta$"),
        ("parsorbitalis-lh_alpha_1", "parsorbitalis-rh_alpha_1", r"Parsorbitalis · $\alpha_1$"),
    ]

    # ── Build panel specs ──────────────────────────────────────────────────────
    panels = []
    for lh_col, rh_col, title in PARSO_BANDS:
        if lh_col not in df_bands.columns or rh_col not in df_bands.columns:
            print(f"  Missing {lh_col}/{rh_col} — skipping.")
            return
        lh = df_bands[lh_col].values.astype(float)
        rh = df_bands[rh_col].values.astype(float)
        li = (lh - rh) / (np.abs(lh) + np.abs(rh) + 1e-8)
        ctrl_li = li[grp_bands == 0]
        tin_li  = li[grp_bands == 1]
        _, p = mannwhitneyu(ctrl_li, tin_li, alternative="two-sided")
        panels.append(dict(title=title, ctrl=ctrl_li, tin=tin_li,
                           p_raw=p, is_parso=True))

    auditory_rois = [r for r in AUDITORY_ROIS if r in df_li.columns]
    ROI_LABELS = {
        "transversetemporal": "Transverse\nTemporal",
        "superiortemporal":   "Superior\nTemporal",
        "supramarginal":      "Supra-\nmarginal",
        "insula":             "Insula",
    }
    for roi in auditory_rois:
        ctrl_li = df_li[df_li["group"] == 0][roi].dropna().values
        tin_li  = df_li[df_li["group"] == 1][roi].dropna().values
        p = 1.0
        if len(ctrl_li) >= 5 and len(tin_li) >= 5:
            _, p = mannwhitneyu(ctrl_li, tin_li, alternative="two-sided")
        panels.append(dict(title=ROI_LABELS.get(roi, roi),
                           ctrl=ctrl_li, tin=tin_li,
                           p_raw=p, is_parso=False))

    # FDR across all panels
    _, p_fdr, _, _ = multipletests([p["p_raw"] for p in panels], method="fdr_bh")
    for panel, pf in zip(panels, p_fdr):
        panel["p_fdr"] = pf

    # ── Figure ────────────────────────────────────────────────────────────────
    n = len(panels)
    fig, axes = plt.subplots(
        1, n, figsize=(2.05 * n, 5.2), sharey=True,
        gridspec_kw={"wspace": 0.06},
    )

    all_li = np.concatenate([np.concatenate([p["ctrl"], p["tin"]]) for p in panels])
    y_lo   = np.percentile(all_li, 0.5)
    y_hi   = np.percentile(all_li, 99.5)
    pad    = (y_hi - y_lo) * 0.18
    y_lo  -= pad;  y_hi += pad

    for ax, panel in zip(axes, panels):
        ctrl_li = panel["ctrl"]
        tin_li  = panel["tin"]
        pf      = panel["p_fdr"]

        # Section shading (parsorbitalis only)
        if panel["is_parso"]:
            ax.set_facecolor(PARSO_BG)

        df_plot = pd.DataFrame({
            "LI":    np.concatenate([ctrl_li, tin_li]),
            "Group": ["Control"] * len(ctrl_li) + ["Tinnitus"] * len(tin_li),
        })

        # ── Boxplot ───────────────────────────────────────────────────────────
        sns.boxplot(
            data=df_plot, x="Group", y="LI", order=["Control", "Tinnitus"],
            palette=palette, width=0.60, fliersize=0, linewidth=1.1,
            boxprops=dict(alpha=0.50),
            medianprops=dict(color="white", linewidth=2.0),
            whiskerprops=dict(linewidth=1.0, alpha=0.8),
            capprops=dict(linewidth=1.0, alpha=0.8),
            ax=ax,
        )

        # ── Strip ─────────────────────────────────────────────────────────────
        sns.stripplot(
            data=df_plot, x="Group", y="LI", order=["Control", "Tinnitus"],
            palette=palette, size=2.8, alpha=0.32, jitter=0.18,
            linewidth=0, ax=ax, zorder=3,
        )
        ax.set_xlim(-0.4, 1.4)

        # Mean diamond
        for xi, vals in enumerate([ctrl_li, tin_li]):
            ax.plot(xi, vals.mean(), "D",
                    color="white", markeredgecolor="#222222",
                    markersize=6, markeredgewidth=1.2, zorder=6)

        # Zero reference
        ax.axhline(0, color=ZERO_COL, linestyle="--", lw=0.9, alpha=0.65, zorder=0)

        # ── Significance bracket ───────────────────────────────────────────────
        stars = ("***" if pf < 0.001 else "**" if pf < 0.01
                 else "*" if pf < 0.05 else "ns")
        y_br  = y_hi - pad * 0.25
        ax.plot([0, 0, 1, 1], [y_br - pad * 0.10, y_br, y_br, y_br - pad * 0.10],
                lw=0.8, color="#555555")
        star_col = "#222222" if stars != "ns" else ZERO_COL
        ax.text(0.5, y_br + pad * 0.04, stars,
                ha="center", va="bottom", fontsize=10,
                fontweight="bold" if stars != "ns" else "normal",
                color=star_col)

        # Mean values below title
        ax.text(0.5, -0.02,
                f"$\\bar{{x}}$: {ctrl_li.mean():+.3f}  /  {tin_li.mean():+.3f}",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=6.5, color="#666666", style="italic")

        # ── Axis styling ──────────────────────────────────────────────────────
        title_col = "#7D3C98" if panel["is_parso"] else "#444444"
        ax.set_title(panel["title"], fontsize=8.5, style="italic",
                     pad=4, color=title_col)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Ctrl", "Tin"], fontsize=8)
        ax.set_ylim(y_lo, y_hi + pad * 0.6)

        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#CCCCCC")
        ax.tick_params(left=False, length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.12, color="#CCCCCC", linewidth=0.6,
                linestyle="--", zorder=0)

    # Y-label only on leftmost panel
    axes[0].set_ylabel("Lateralisation Index  (LI)", fontsize=9.5)
    axes[0].tick_params(left=True, length=3, labelsize=8)

    # Section header labels above the two parsorbitalis panels
    for ax in axes[:2]:
        ax.annotate(
            "FPN · Parsorbitalis",
            xy=(0.5, 1.0), xycoords="axes fraction",
            xytext=(0.5, 1.10), textcoords="axes fraction",
            ha="center", va="bottom", fontsize=7.5,
            color="#7D3C98", style="italic",
            annotation_clip=False,
        )

    fig.suptitle(
        r"Lateralisation Index  (LI $>$ 0: left-dominant  ·  LI $<$ 0: right-dominant)"
        "\n◆ = group mean  |  FDR-corrected across all panels",
        fontsize=8.5, style="italic", color="#444444", y=1.01,
    )

    fpath = save_dir / "lateralization_combined.pdf"
    fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {fpath}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data …")
    df = _load_data()
    roi_cols = _get_roi_columns(df)
    print(f"  ROI columns detected: {len(roi_cols)}")

    # ── Part A: Yeo-7 network analysis ────────────────────────────────────
    print("\n── A. Yeo-7 network aggregation ──")
    df_net = _compute_network_scores(df, roi_cols)
    print("  Plotting radar …")
    plot_network_radar(df_net, save_dir=FIGURES_DIR)
    print("  Plotting network bar chart …")
    plot_network_bar(df_net, save_dir=FIGURES_DIR, tables_dir=TABLES_DIR)

    # ── Part B: Lateralization index ──────────────────────────────────────
    print("\n── B. Lateralization index ──")
    df_li = _compute_lateralization(df, roi_cols)
    print("  Plotting lateralization violin …")
    plot_lateralization_violin(df_li, save_dir=FIGURES_DIR, tables_dir=TABLES_DIR)
    print("  Plotting lateralization scatter …")
    plot_lateralization_scatter(df, roi_cols, save_dir=FIGURES_DIR)

    # ── Part C: Parsorbitalis band-specific LI ────────────────────────────
    print("\n── C. Parsorbitalis band-specific LI ──")
    plot_parsorbitalis_li(save_dir=FIGURES_DIR)

    # ── Part D: Combined lateralisation figure (panels f + g merged) ──────
    print("\n── D. Combined lateralisation figure ──")
    plot_lateralization_combined(df_li, save_dir=FIGURES_DIR)

    print(f"\nAll outputs → {RESULTS_DIR}")
    print("Done.")
