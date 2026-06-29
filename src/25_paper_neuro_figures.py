"""
25_paper_neuro_figures.py — Four supplementary paper figures (Discussion §9 A–D).

  A. Normative model quality
       KDE distributions of Z-scores (control LOSO vs tinnitus full-model) for
       the top SHAP features.  Validates that normative modelling correctly captures
       the control distribution and reveals tinnitus deviation.
       → figures/25_paper_neuro/A_normative_quality.pdf

  B. Per-site classification performance
       Heatmap: sensitivity, specificity, balanced-accuracy per site (J_bands_pli_lgbm).
       → figures/25_paper_neuro/B_site_performance.pdf

  C. SHAP × Yeo-7 network bar chart
       Aggregate mean |SHAP| per feature, summed per network.
       Shows FPN ≫ DAN ≫ DMN as the dominant networks.
       → figures/25_paper_neuro/C_shap_network_bar.pdf

  D. Brain parcellation heatmap
       Project mean |SHAP| per ROI onto a flat parcellation grid, grouped by
       Yeo-7 network and sorted by SHAP within network.
       Optionally also renders MNE brain surface views (lateral + medial,
       both hemispheres) if pyvistaqt is available.
       → figures/25_paper_neuro/D_brain_parcellation.pdf
       → figures/25_paper_neuro/D_brain_surface.png  (if MNE rendering works)

Run from src/:  python 25_paper_neuro_figures.py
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
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score, confusion_matrix


# ── Paths ──────────────────────────────────────────────────────────────────────

TINNORM_DIR  = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
RESULTS_DIR  = TINNORM_DIR / "results"
FIGURES_DIR  = RESULTS_DIR / "figures" / "25_paper_neuro"
TABLES_DIR   = RESULTS_DIR / "tables"
MATERIAL_DIR = Path("../material")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR   = TINNORM_DIR / "models" / "preproc_2" / "source" / "regional_pli"
BEST_CLF_DIR = TINNORM_DIR / "clfs" / "J_bands_pli_lgbm"
FEAT_CSV     = TINNORM_DIR / "diffusive_mm" / "source_preproc_2_pli_bands.csv"
MASTER_CSV   = MATERIAL_DIR / "master_clean.csv"


# ── Yeo-7 mapping (same as script 23) ─────────────────────────────────────────

ROI_TO_NETWORK = {
    "bankssts":               "VAN",
    "caudalanteriorcingulate": "DMN",
    "caudalmiddlefrontal":    "DAN",
    "cuneus":                 "VIS",
    "entorhinal":             "LIM",
    "frontalpole":            "LIM",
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
    "parahippocampal":        "LIM",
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
    "temporalpole":           "LIM",
    "transversetemporal":     "SMN",
}
NETWORKS     = ["VIS", "SMN", "DAN", "VAN", "LIM", "FPN", "DMN"]
NETWORK_COLORS = {
    "VIS": "#7b68ee", "SMN": "#4caf50", "DAN": "#ff9800",
    "VAN": "#f06292", "LIM": "#26A69A", "FPN": "#1976d2", "DMN": "#e53935",
}

BAND_ORDER = ["delta", "theta",
              "alpha_0", "alpha_1", "alpha_2",
              "beta_0",  "beta_1",  "beta_2",  "beta_3",
              "gamma"]
BAND_LABELS = {
    "delta":   "δ",  "theta":   "θ",
    "alpha_0": "α₀", "alpha_1": "α₁", "alpha_2": "α₂",
    "beta_0":  "β₀", "beta_1":  "β₁", "beta_2":  "β₂", "beta_3": "β₃",
    "gamma":   "γ",
}

CTRL_COLOR = "#2471A3"
TIN_COLOR  = "#C0392B"

SITE_ORDER = ["austin", "dublin", "ghent", "illinois", "regensburg", "tuebingen", "zuerich"]
SITE_COLORS = dict(zip(SITE_ORDER, sns.color_palette("husl", len(SITE_ORDER))))


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _despine(ax, lw: float = 1.5):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines["left"].set_linewidth(lw)
    ax.spines["bottom"].set_linewidth(lw)
    ax.tick_params(width=lw, length=4)


def _save(fig, name: str, dpi: int = 200):
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path.name}")


def _load_shap_mean_abs():
    df = pd.read_csv(TABLES_DIR / "shap_mean_abs.csv")
    pattern = re.compile(r'^(.+)-(lh|rh)_(.+)$')
    rows = []
    for _, r in df.iterrows():
        m = pattern.match(str(r["feature"]))
        if m:
            rows.append({
                "feature": r["feature"],
                "roi": m.group(1),
                "hemi": m.group(2),
                "band": m.group(3),
                "mean_abs_shap": float(r["mean_abs_shap"]),
                "network": ROI_TO_NETWORK.get(m.group(1), "?"),
            })
    return pd.DataFrame(rows)


# ── Figure B_shap: Top-15 SHAP lollipop (replaces shap beeswarm for paper) ────

# Spectral: slow (indigo) → fast (crimson) — consistent with network-bar stacked
_SHAP_BAND_PALETTE = {
    "delta":   "#37306B",
    "theta":   "#1565C0",
    "alpha_0": "#0277BD",
    "alpha_1": "#00838F",
    "alpha_2": "#00695C",
    "beta_0":  "#2E7D32",
    "beta_1":  "#558B2F",
    "beta_2":  "#F9A825",
    "beta_3":  "#E65100",
    "gamma":   "#B71C1C",
}


def fig_b_shap_top12(top_k: int = 15):
    """
    Advanced horizontal lollipop of top-k SHAP features.
    - stem colour = Yeo-7 network  |  dot colour = frequency band
    - fold std shown as shaded span behind each stem
    - rank badge on the left
    Reads shap_mean_abs.csv + optional shap_values.npy for fold-level stds.
    → figures/25_paper_neuro/B_shap_top12.pdf
    """
    print("\n── B_shap. Top-15 SHAP lollipop ───────────────────────────────────")
    df = _load_shap_mean_abs()
    if df.empty:
        print("  shap_mean_abs.csv missing — skipping.")
        return

    df = df.sort_values("mean_abs_shap", ascending=False).head(top_k)
    df = df.sort_values("mean_abs_shap", ascending=True).reset_index(drop=True)

    # ── Load per-fold std (optional) ──────────────────────────────────────────
    fold_stds = {}
    shap_npy  = TABLES_DIR / "shap_values.npy"
    fold_npy  = TABLES_DIR / "shap_fold_membership.npy"
    feat_npy  = TABLES_DIR / "shap_feature_names.npy"
    if shap_npy.exists() and fold_npy.exists() and feat_npy.exists():
        shap_arr   = np.load(shap_npy,  allow_pickle=True)   # (n, n_feat, 2)
        fold_ids   = np.load(fold_npy,  allow_pickle=True)
        feat_names = np.load(feat_npy,  allow_pickle=True)
        shap_tin   = np.abs(shap_arr[:, :, 1])               # tinnitus class
        for feat in df["feature"]:
            idx_arr = np.where(feat_names == feat)[0]
            if len(idx_arr):
                idx = idx_arr[0]
                fold_means = [shap_tin[fold_ids == f, idx].mean()
                              for f in np.unique(fold_ids)]
                fold_stds[feat] = float(np.std(fold_means))
        print(f"  fold-level stds loaded for {len(fold_stds)} features")
    else:
        print("  shap .npy files not found — plotting without error spans")

    # ── Layout ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8.5, max(5.0, 0.50 * top_k)))
    y_pos = np.arange(len(df))
    xmax  = df["mean_abs_shap"].max()

    for i, row in df.iterrows():
        net_col  = NETWORK_COLORS.get(row["network"], "#888888")
        band_col = _SHAP_BAND_PALETTE.get(row["band"], "#888888")
        val      = row["mean_abs_shap"]
        std      = fold_stds.get(row["feature"], 0.0)
        rank     = top_k - i                                  # 1 = best

        # Alternating row stripe
        if i % 2 == 0:
            ax.axhspan(i - 0.47, i + 0.47, color="#F5F5F5", zorder=0)

        # Fold-std shaded span behind stem
        if std > 0:
            ax.fill_betweenx(
                [i - 0.22, i + 0.22],
                max(0, val - std), val + std,
                color=net_col, alpha=0.18, linewidth=0, zorder=1,
            )

        # Stem (network colour)
        ax.plot([0, val], [i, i], color=net_col, lw=2.2,
                solid_capstyle="round", alpha=0.88, zorder=2)

        # Head: network-fill, band-border (dual encoding)
        ax.scatter([val], [i], s=90, color=net_col, zorder=4,
                   edgecolors=band_col, linewidths=2.0)

        # Value annotation
        offset = std + xmax * 0.022 if std else xmax * 0.022
        ax.text(val + offset, i, f"{val:.3f}",
                va="center", fontsize=7.5, color=net_col, fontweight="bold")

        # Rank badge (left margin)
        ax.text(-xmax * 0.07, i, f"#{rank}",
                ha="center", va="center", fontsize=7,
                color="#AAAAAA", style="italic")

    # Y-tick labels: roi-hemi · band_symbol  (network colour)
    def _lbl(row):
        band_sym = BAND_LABELS.get(row["band"], row["band"])
        return f"{row['roi']}-{row['hemi']}  ·  {band_sym}"

    ax.set_yticks(y_pos)
    ax.set_yticklabels([_lbl(r) for _, r in df.iterrows()], fontsize=8.5)
    for ytick, net in zip(ax.get_yticklabels(), df["network"].values):
        ytick.set_color(NETWORK_COLORS.get(net, "#444444"))
        ytick.set_fontweight("bold")

    ax.set_xlabel("Mean |SHAP|  (tinnitus class, aggregated across LOSO folds)",
                  fontsize=9.5)
    ax.set_title(
        f"Top {top_k} SHAP features\n"
        "label colour = Yeo-7 network  ·  dot border = frequency band",
        fontsize=9, style="italic", color="#444444",
    )
    ax.set_xlim(-xmax * 0.09, xmax * 1.22)
    ax.set_ylim(-0.7, top_k - 0.3)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(left=False, length=3, labelsize=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.15, color="#CCCCCC", linewidth=0.7, linestyle="--")

    # Compact band-colour legend (bottom-right)
    band_handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="white", markeredgecolor=_SHAP_BAND_PALETTE[b],
                   markeredgewidth=2.0, markersize=7,
                   label=BAND_LABELS.get(b, b))
        for b in BAND_ORDER
        if b in df["band"].values
    ]
    ax.legend(handles=band_handles, title="Band (dot border)",
              title_fontsize=7.5, fontsize=7,
              frameon=False, ncol=2,
              loc="lower right",
              prop={"style": "italic", "size": 7})

    fig.tight_layout()
    _save(fig, "B_shap_top12.pdf")


# ── Figure B_beeswarm: custom SHAP beeswarm (no shap library needed) ──────────

def _beeswarm_y(shap_vals: np.ndarray, max_spread: float = 0.42,
                n_bins: int = 60) -> np.ndarray:
    """
    Bin-and-stack beeswarm y-offsets for one horizontal row.
    Dots in the same x-bin are stacked: 0, +step, -step, +2*step, …
    """
    n = len(shap_vals)
    if n == 0:
        return np.array([])
    x_min, x_max = shap_vals.min(), shap_vals.max()
    span = x_max - x_min
    bin_w = span / n_bins if span > 0 else 1.0
    bins  = np.clip(((shap_vals - x_min) / bin_w).astype(int), 0, n_bins - 1)

    y_off = np.zeros(n, dtype=float)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        cnt = len(idx)
        if cnt <= 1:
            continue
        step = max_spread / max(cnt // 2, 1)
        for k, i in enumerate(idx):
            if k == 0:
                y_off[i] = 0.0
            elif k % 2 == 1:
                y_off[i] = +((k + 1) // 2) * step
            else:
                y_off[i] = -((k + 0) // 2) * step
    return y_off


def fig_b_shap_beeswarm(top_k: int = 15):
    """
    Custom SHAP beeswarm for the top-k features (tinnitus class).
    Dot x = SHAP value, dot colour = normalised feature value (blue→red).
    No shap library required — reads shap_values.npy + FEAT_CSV directly.
    → figures/25_paper_neuro/B_shap_beeswarm.pdf
    """
    print("\n── B_beeswarm. SHAP beeswarm ──────────────────────────────────────")

    shap_npy = TABLES_DIR / "shap_values.npy"
    feat_npy = TABLES_DIR / "shap_feature_names.npy"
    for p in [shap_npy, feat_npy, FEAT_CSV]:
        if not p.exists():
            print(f"  Missing: {p} — skipping.")
            return

    shap_arr   = np.load(shap_npy,  allow_pickle=True)   # (544, 680, 2)
    feat_names = np.load(feat_npy,  allow_pickle=True)   # (680,)
    shap_tin   = shap_arr[:, :, 1]                       # tinnitus class

    # Top-k features by mean |SHAP|
    global_mean = np.abs(shap_tin).mean(axis=0)
    top_idxs    = np.argsort(global_mean)[::-1][:top_k]
    top_names   = feat_names[top_idxs]                   # best-first

    # Load only needed feature columns (match CSV names)
    df_feat = pd.read_csv(FEAT_CSV, usecols=["group"] + list(top_names))

    # ── Parse network & band for each top feature ─────────────────────────────
    import re
    _pat = re.compile(r'^(.+)-(lh|rh)_(.+)$')

    def _parse(name):
        m = _pat.match(name)
        if m:
            return m.group(1), m.group(2), m.group(3)
        return name, "", ""

    meta = {n: _parse(n) for n in top_names}   # name → (roi, hemi, band)

    # ── Feature-value colourmap: blue (low) → white → red (high) ─────────────
    feat_cmap = LinearSegmentedColormap.from_list(
        "shap_feat", ["#2471A3", "#85C1E9", "#F9F9F9", "#F1948A", "#C0392B"]
    )

    # Plot: features in ascending mean|SHAP| order (best at top of figure)
    feat_order = list(top_names[::-1])   # index 0 → rank-15 (bottom), last → rank-1 (top)

    fig, ax = plt.subplots(figsize=(9.5, max(5.5, top_k * 0.54)))
    y_pos_map = {feat: i for i, feat in enumerate(feat_order)}

    all_shap = shap_tin[:, top_idxs].ravel()
    x_abs_max = np.percentile(np.abs(all_shap), 99) * 1.1

    for feat in feat_order:
        idx      = np.where(feat_names == feat)[0][0]
        y_center = y_pos_map[feat]
        roi, hemi, band = meta[feat]
        net_col  = NETWORK_COLORS.get(ROI_TO_NETWORK.get(roi, "?"), "#888888")

        sv = shap_tin[:, idx]                      # (544,) SHAP values

        # Normalise feature values for colour (5th–95th pctile clipping)
        fv = df_feat[feat].values.astype(float)
        p5, p95 = np.percentile(fv, [5, 95])
        fv_norm = np.clip((fv - p5) / max(p95 - p5, 1e-10), 0.0, 1.0)

        # Alternating row stripe
        if y_center % 2 == 0:
            ax.axhspan(y_center - 0.48, y_center + 0.48,
                       color="#F5F5F5", zorder=0, linewidth=0)

        # Beeswarm y-offsets (bin-and-stack)
        y_off = _beeswarm_y(sv, max_spread=0.42, n_bins=55)

        # Scatter — each dot coloured by feature value
        sc = ax.scatter(sv, y_center + y_off,
                        c=fv_norm, cmap=feat_cmap, vmin=0, vmax=1,
                        s=5, alpha=0.80, linewidths=0, zorder=3)

        # Subtle network-coloured tick spine (thin vertical bar at y-axis)
        ax.plot([0, 0], [y_center - 0.48, y_center + 0.48],
                color=net_col, lw=3.5, alpha=0.30, zorder=2,
                solid_capstyle="butt")

    # ── Vertical zero line ────────────────────────────────────────────────────
    ax.axvline(0, color="#666666", lw=0.9, linestyle="--", alpha=0.55, zorder=1)

    # ── Y-tick labels (network-coloured) ──────────────────────────────────────
    def _lbl(name):
        roi, hemi, band = meta[name]
        band_sym = BAND_LABELS.get(band, band)
        return f"{roi}-{hemi}  ·  {band_sym}"

    ax.set_yticks(range(top_k))
    ax.set_yticklabels([_lbl(f) for f in feat_order], fontsize=8.5)
    for ytick, feat in zip(ax.get_yticklabels(), feat_order):
        roi, _, _ = meta[feat]
        net = ROI_TO_NETWORK.get(roi, "?")
        ytick.set_color(NETWORK_COLORS.get(net, "#444444"))
        ytick.set_fontweight("bold")

    # ── Colorbar ──────────────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=feat_cmap, norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.35, aspect=18, pad=0.015,
                        location="right")
    cbar.set_label("Feature value\n(low → high)", fontsize=8, labelpad=4)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["low", "mid", "high"])
    cbar.ax.tick_params(labelsize=7.5)

    # ── Styling ───────────────────────────────────────────────────────────────
    ax.set_xlabel("SHAP value  (tinnitus class — positive = pushes toward tinnitus)",
                  fontsize=9.5)
    ax.set_title(
        f"SHAP beeswarm — top {top_k} features\n"
        "dot colour = feature value  ·  label colour = Yeo-7 network",
        fontsize=9.5, style="italic", color="#444444",
    )
    ax.set_xlim(-x_abs_max, x_abs_max)
    ax.set_ylim(-0.65, top_k - 0.35)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(left=False, length=3, labelsize=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.12, color="#CCCCCC", linewidth=0.7, linestyle="--")

    fig.tight_layout()
    _save(fig, "B_shap_beeswarm.pdf")


# ── Figure A: Normative model quality ─────────────────────────────────────────

def fig_a_normative_quality():
    print("\n── A. Normative model quality ─────────────────────────────────────")

    ctrl_z_path = MODELS_DIR / "loso" / "loso_controls_Z.csv"
    tin_z_path  = MODELS_DIR / "full_model" / "results" / "Z_test.csv"
    if not ctrl_z_path.exists() or not tin_z_path.exists():
        print(f"  Missing Z-score files — skipping Figure A.")
        return

    ctrl_z = pd.read_csv(ctrl_z_path)
    tin_z  = pd.read_csv(tin_z_path)

    # Top SHAP features (ROI_theta_pli naming in Z-score files)
    df_shap = _load_shap_mean_abs()
    top_feats = df_shap.sort_values("mean_abs_shap", ascending=False).head(8)

    # Map shap feature name → Z-score column name  (add _pli suffix)
    feat_map = {}
    for _, row in top_feats.iterrows():
        z_col = f"{row['roi']}-{row['hemi']}_{row['band']}_pli"
        if z_col in ctrl_z.columns and z_col in tin_z.columns:
            feat_map[row["feature"]] = z_col
        if len(feat_map) == 6:
            break

    if not feat_map:
        print("  Could not map SHAP features to Z-score columns — skipping.")
        return

    n_feats = len(feat_map)
    fig, axes = plt.subplots(1, n_feats, figsize=(2.4 * n_feats, 3.8), sharey=False)
    if n_feats == 1:
        axes = [axes]

    x_range = np.linspace(-6, 10, 300)
    # Reference N(0,1) curve
    from scipy.stats import norm as sp_norm
    ref_y = sp_norm.pdf(x_range)

    # Compute KDEs first so we can set a shared ylim
    kde_data = {}
    for feat_name, z_col in feat_map.items():
        ctrl_vals = ctrl_z[z_col].dropna().values
        tin_vals  = tin_z[z_col].dropna().values
        kde_ctrl  = gaussian_kde(ctrl_vals, bw_method=0.4)
        kde_tin   = gaussian_kde(tin_vals,  bw_method=0.4)
        kde_data[feat_name] = (z_col, ctrl_vals, tin_vals, kde_ctrl, kde_tin)

    from scipy.stats import norm as sp_norm
    ref_y = sp_norm.pdf(x_range)
    global_ymax = max(
        max(kde_ctrl(x_range).max(), kde_tin(x_range).max(), ref_y.max())
        for _, _, _, kde_ctrl, kde_tin in kde_data.values()
    ) * 1.12

    for ax, (feat_name, (z_col, ctrl_vals, tin_vals, kde_ctrl, kde_tin)) in \
            zip(axes, kde_data.items()):
        ax.plot(x_range, ref_y,    color="#AAAAAA", lw=1.2, ls="--", label="N(0,1)", zorder=1)
        ax.fill_between(x_range, kde_ctrl(x_range), alpha=0.30, color=CTRL_COLOR)
        ax.plot(x_range, kde_ctrl(x_range), color=CTRL_COLOR, lw=1.8, label="Control")
        ax.fill_between(x_range, kde_tin(x_range), alpha=0.30, color=TIN_COLOR)
        ax.plot(x_range, kde_tin(x_range),  color=TIN_COLOR,  lw=1.8, label="Tinnitus")
        ax.axvline(0, color="#BBBBBB", lw=0.8, ls=":")

        roi_base, hemi_band = feat_name.rsplit("-", 1)
        hemi, band = hemi_band.split("_", 1)
        band_nice = BAND_LABELS.get(band, band)
        net = ROI_TO_NETWORK.get(roi_base, "?")
        label = f"{roi_base}\n{hemi} · {band_nice} [{net}]"
        ax.set_title(label, fontsize=7.5, pad=4)
        ax.set_xlabel("Z-score", fontsize=8)
        ax.set_xlim(-6, 10)
        ax.set_ylim(0, global_ymax)
        _despine(ax)
        ax.tick_params(labelsize=7)

    axes[0].set_ylabel("Density", fontsize=8)
    # Remove yticks from non-first panels (same scale is shown by axis[0])
    for ax in axes[1:]:
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)

    handles = [
        mpatches.Patch(color="#AAAAAA", label="N(0,1) ref."),
        mpatches.Patch(color=CTRL_COLOR, label="Control (LOSO)"),
        mpatches.Patch(color=TIN_COLOR,  label="Tinnitus (full model)"),
    ]
    fig.legend(handles=handles, loc="upper right", fontsize=7.5,
               bbox_to_anchor=(1.0, 1.02), frameon=False)
    fig.suptitle("Normative model Z-score distributions — top SHAP features",
                 fontsize=9, y=1.03)
    fig.tight_layout()
    _save(fig, "A_normative_quality.pdf")


# ── Figure A2: Signed Z-score asymmetry (hyper vs hypo deviation) ─────────────

def fig_a2_zscore_asymmetry(top_k: int = 20):
    """
    For the top-k SHAP features, plot the proportion of tinnitus subjects with
    Z > +1.96 (hyperdeviation, right/red) vs Z < -1.96 (hypodeviation, left/blue),
    against the expected 2.5% baseline (dashed line each side).
    Saved to A2_zscore_asymmetry.pdf
    """
    print("\n── A2. Signed Z-score asymmetry ───────────────────────────────────")

    Z_PATHS = {
        "power":        TINNORM_DIR / "models" / "preproc_2" / "source" / "power"        / "loso" / "loso_controls_Z.csv",
        "regional_pli": TINNORM_DIR / "models" / "preproc_2" / "source" / "regional_pli" / "loso" / "loso_controls_Z.csv",
    }
    TIN_Z_PATH = MODELS_DIR / "full_model" / "results" / "Z_test.csv"

    if not TIN_Z_PATH.exists():
        print("  Missing tinnitus Z-score file — skipping.")
        return

    tin_z = pd.read_csv(TIN_Z_PATH)

    # Load top SHAP features for ordering
    shap_csv = TABLES_DIR / "shap_mean_abs.csv"
    if not shap_csv.exists():
        print("  Missing shap_mean_abs.csv — skipping.")
        return
    df_shap = pd.read_csv(shap_csv)
    # Feature names in SHAP table are like "parsorbitalis-rh_theta"
    # Z-score columns are like "parsorbitalis-rh_theta_pli"
    top_feats = df_shap.sort_values("mean_abs_shap", ascending=False).head(top_k)

    records = []
    for _, row in top_feats.iterrows():
        feat = str(row["feature"])          # e.g. "parsorbitalis-rh_theta"
        z_col = feat + "_pli"               # column name in tinnitus Z CSV
        if z_col not in tin_z.columns:
            z_col = feat                    # fallback without suffix
        if z_col not in tin_z.columns:
            continue
        vals = tin_z[z_col].dropna().values
        n = len(vals)
        if n == 0:
            continue
        pct_hyper = 100 * (vals >  1.96).sum() / n
        pct_hypo  = 100 * (vals < -1.96).sum() / n

        # Readable label
        parts = feat.rsplit("_", 1)
        roi_hemi = parts[0]
        band = parts[1] if len(parts) == 2 else ""
        band_nice = BAND_LABELS.get(band, band)
        net = ROI_TO_NETWORK.get(roi_hemi.rsplit("-", 1)[0], "?")
        label = f"{roi_hemi}  {band_nice}  [{net}]"

        records.append({"label": label, "hyper": pct_hyper, "hypo": pct_hypo,
                         "shap": float(row["mean_abs_shap"])})

    if not records:
        print("  No matching Z-score columns found — skipping.")
        return

    df = pd.DataFrame(records).reset_index(drop=True)
    df = df.sort_values("hyper", ascending=True)   # highest hyper at top

    HYPER_COLOR = "#C0392B"
    HYPO_COLOR  = "#2E86C1"
    NET_PALETTE = {
        "FPN": "#9B59B6", "DAN": "#3498DB", "DMN": "#E74C3C",
        "VAN": "#1ABC9C", "LIM": "#26A69A", "SMN": "#F39C12",
        "VIS": "#95A5A6", "?": "#AAAAAA",
    }

    fig, ax = plt.subplots(figsize=(7.5, max(4, 0.42 * len(df))))
    y_pos = np.arange(len(df))

    # Alternating row background for readability
    for i in range(len(df)):
        if i % 2 == 0:
            ax.axhspan(i - 0.46, i + 0.46, color="#F5F5F5", zorder=0)

    # Lollipop stems
    for i, (h, ho) in enumerate(zip(df["hyper"].values, df["hypo"].values)):
        ax.plot([0, h],   [i, i], color=HYPER_COLOR, lw=2.2, solid_capstyle="round",
                alpha=0.85, zorder=2)
        ax.plot([0, -ho], [i, i], color=HYPO_COLOR,  lw=2.2, solid_capstyle="round",
                alpha=0.85, zorder=2)

    # Lollipop heads
    ax.scatter( df["hyper"].values, y_pos, color=HYPER_COLOR, s=55, zorder=4,
                edgecolors="white", linewidths=0.8)
    ax.scatter(-df["hypo"].values,  y_pos, color=HYPO_COLOR,  s=55, zorder=4,
                edgecolors="white", linewidths=0.8)

    # ±2.5% expected baseline
    for v, side in [(2.5, "right"), (-2.5, "left")]:
        ax.axvline(v, color="#888888", lw=0.9, ls="--", alpha=0.55, zorder=1)
    ax.axvline(0, color="#CCCCCC", lw=0.9, zorder=1)

    # Value labels — only show if ≥ 1%
    for i, (h, ho) in enumerate(zip(df["hyper"].values, df["hypo"].values)):
        if h >= 1:
            ax.text(h + 0.5, i, f"{h:.0f}%", va="center", fontsize=6.5,
                    color=HYPER_COLOR, fontweight="bold")
        if ho >= 1:
            ax.text(-ho - 0.5, i, f"{ho:.0f}%", va="center", ha="right",
                    fontsize=6.5, color=HYPO_COLOR, fontweight="bold")

    # Network color dots on y-axis labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["label"].values, fontsize=7.2)
    for ytick, net in zip(ax.get_yticklabels(), df["label"].values):
        net_key = net.rsplit("[", 1)[-1].rstrip("]") if "[" in net else "?"
        ytick.set_color(NET_PALETTE.get(net_key, "#444444"))

    ax.set_xlabel("% tinnitus subjects with extreme deviation", fontsize=9)
    ax.set_title("Signed Z-score asymmetry — top SHAP features\n"
                 "Hyperdeviation (red, right)  ·  Hypodeviation (blue, left)  ·  "
                 "dashed: expected 2.5%",
                 fontsize=8.5, color="#444444", pad=6)

    # Spine cleanup
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(left=False, labelsize=7.5, length=3)

    fig.tight_layout()
    _save(fig, "A2_zscore_asymmetry.pdf")


# ── Figure B2: Per-modality calibration of control LOSO Z-scores ──────────────

def fig_b2_calibration():
    """
    Per-modality calibration of control LOSO Z-scores.
    For each modality, pool control Z-scores across all features that are not
    extreme BLR-fitting failures (|col_mean| < 5 and col_SD < 5), then plot
    KDE vs N(0,1). Annotations show the median per-column mean and SD.
    → figures/25_paper_neuro/B2_calibration.pdf
    """
    print("\n── B2. Per-modality calibration ───────────────────────────────────")

    MODELS_BASE = TINNORM_DIR / "models" / "preproc_2" / "source"
    MODALITIES = [
        ("Spectral power",  MODELS_BASE / "power"        / "loso" / "loso_controls_Z.csv", "#E67E22"),
        ("Regional PLI",    MODELS_BASE / "regional_pli" / "loso" / "loso_controls_Z.csv", "#1976D2"),
        ("Global PLI",      MODELS_BASE / "global_pli"   / "loso" / "loso_controls_Z.csv", "#27AE60"),
    ]

    for name, path, _ in MODALITIES:
        if not path.exists():
            print(f"  Missing {path} — skipping.")
            return

    from scipy.stats import norm as sp_norm

    # Refined palette — distinct but muted
    MOD_COLORS = {
        "Spectral power":  "#C0392B",   # deep red (biased modality)
        "Regional PLI":    "#2471A3",   # steel blue
        "Global PLI":      "#1E8449",   # forest green
    }

    NON_FEAT = {"subject_id", "subject_ids", "observations", "site", "group"}
    x_range  = np.linspace(-5, 7, 600)
    ref_y    = sp_norm.pdf(x_range)

    # Pre-load all KDE data so we can set a shared ylim
    panels = []
    for mod_name, z_path, _ in MODALITIES:
        df        = pd.read_csv(z_path)
        feat_cols = [c for c in df.columns if c not in NON_FEAT]
        data      = df[feat_cols].apply(pd.to_numeric, errors="coerce")
        col_means = data.mean()
        col_sds   = data.std()
        ok_cols   = col_means.index[(col_means.abs() < 5) & (col_sds < 5)].tolist()
        data      = data[ok_cols]
        med_mean  = float(col_means[ok_cols].median())
        med_sd    = float(col_sds[ok_cols].median())
        pct_out   = 100.0 * float((data.abs() > 1.96).values.mean())
        z_vals    = data.values.flatten()
        z_vals    = z_vals[np.isfinite(z_vals)]
        kde_y     = gaussian_kde(z_vals, bw_method=0.08)(x_range)
        panels.append((mod_name, kde_y, med_mean, med_sd, pct_out))
        print(f"  {mod_name}: median_mean={med_mean:+.3f}  median_SD={med_sd:.3f}  |Z|>1.96={pct_out:.1f}%")

    global_ymax = max(p[1].max() for p in panels)
    ylim = (0.0, global_ymax * 1.22)

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.6), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.17, wspace=0.10)

    for ax, (mod_name, kde_y, med_mean, med_sd, pct_out) in zip(axes, panels):
        color = MOD_COLORS[mod_name]

        # N(0,1) reference — light ghost line
        ax.plot(x_range, ref_y, color="#BBBBBB", lw=1.3, ls="--", zorder=1)

        # KDE fill + bold line
        ax.fill_between(x_range, kde_y, alpha=0.18, color=color, zorder=2)
        ax.plot(x_range, kde_y, color=color, lw=2.3, zorder=3)

        # ±1.96 threshold markers
        for v in (-1.96, 1.96):
            ax.axvline(v, color="#AAAAAA", lw=0.75, ls=":", zorder=0)

        # Zero line
        ax.axvline(0, color="#E0E0E0", lw=0.7, zorder=0)

        # Stats — no box, right-aligned, compact
        stats = (f"$\\bar{{\\mu}}={med_mean:+.3f}$\n"
                 f"$\\bar{{\\sigma}}={med_sd:.3f}$\n"
                 f"$|Z|>1.96$: {pct_out:.1f}%")
        ax.text(0.97, 0.96, stats, transform=ax.transAxes,
                ha="right", va="top", fontsize=7.2, color="#444444",
                linespacing=1.6)

        # Title in modality color
        ax.set_title(mod_name, fontsize=10, fontweight="bold", color=color, pad=5)
        ax.set_xlabel("LOSO Z-score", fontsize=8.5)
        ax.set_xlim(-5, 7)
        ax.set_ylim(ylim)
        ax.tick_params(labelsize=7.5, length=3)

        # Spine cleanup — keep only bottom; left only on first panel
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#CCCCCC")
        ax.tick_params(left=False)
        if ax is axes[0]:
            ax.set_ylabel("Density", fontsize=8.5)

    _save(fig, "B2_calibration.pdf")


# ── Figure B: Per-site classification performance ─────────────────────────────

def fig_b_site_performance():
    print("\n── B. Per-site classification performance ────────────────────────")

    y     = np.load(BEST_CLF_DIR / "y.npy")
    y_prob = np.load(BEST_CLF_DIR / "y_prob.npy")
    y_pred = (y_prob >= 0.5).astype(int)

    df_feat   = pd.read_csv(FEAT_CSV, usecols=["subject_ids", "group"])
    df_master = pd.read_csv(MASTER_CSV)
    df_feat   = df_feat.rename(columns={"subject_ids": "subject_id"})
    df_feat["subject_id"] = df_feat["subject_id"].astype(str)
    df_master["subject_id"] = df_master["subject_id"].astype(str)
    df_merged = df_feat.merge(df_master[["subject_id", "site"]], on="subject_id", how="left")
    sites_arr = df_merged["site"].values

    rows = []
    for site in SITE_ORDER:
        idx = np.where(sites_arr == site)[0]
        if len(idx) == 0:
            continue
        yt   = y[idx]
        yp   = y_prob[idx]
        ypred = y_pred[idx]

        if len(np.unique(yt)) < 2:
            auc = np.nan
        else:
            auc = roc_auc_score(yt, yp)

        n_ctrl = (yt == 0).sum()
        n_tin  = (yt == 1).sum()

        tn, fp, fn, tp = (0, 0, 0, 0)
        if n_ctrl > 0 and n_tin > 0:
            tn, fp, fn, tp = confusion_matrix(yt, ypred).ravel()

        sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        ppv  = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        npv  = tn / (tn + fn) if (tn + fn) > 0 else np.nan
        balacc = (sens + spec) / 2 if not (np.isnan(sens) or np.isnan(spec)) else np.nan

        rows.append({
            "site": site.capitalize(),
            "n_ctrl": n_ctrl,
            "n_tin": n_tin,
            "AUC": auc,
            "Sensitivity": sens,
            "Specificity": spec,
            "PPV": ppv,
            "NPV": npv,
            "Bal.Acc": balacc,
        })

    df_perf = pd.DataFrame(rows)
    print(df_perf[["site", "n_ctrl", "n_tin", "AUC", "Sensitivity", "Specificity", "Bal.Acc"]].to_string(index=False))

    # Save table
    df_perf.to_csv(TABLES_DIR / "site_clf_performance.csv", index=False)

    # ── Bubble heatmap: size + colour both encode metric value ────────────────
    metrics   = ["AUC", "Sensitivity", "Specificity", "PPV", "NPV", "Bal.Acc"]
    hm_data   = df_perf.set_index("site")[metrics]
    site_labels = [f"{r['site']}  (n={r['n_ctrl']+r['n_tin']})"
                   for _, r in df_perf.iterrows()]

    n_sites, n_met = len(site_labels), len(metrics)
    VMIN, VMAX = 0.50, 0.95

    # Purplish cubehelix: dark purple (low) → light lavender/white (high)
    cmap = sns.cubehelix_palette(
        as_cmap=True, start=2.6, rot=0.1, dark=0.15, light=0.94, reverse=False
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    # Equal aspect so circles look round and cells are square
    ax.set_aspect("equal")

    # Cell separator lines — thick black grid including outer border
    for x in np.arange(-0.5, n_met, 1):
        ax.axvline(x, color="black", lw=1.8, zorder=1)
    for y in np.arange(-0.5, n_sites, 1):
        ax.axhline(y, color="black", lw=1.8, zorder=1)

    for i in range(n_sites):
        for j in range(n_met):
            val = hm_data.values[i, j]
            if np.isnan(val):
                continue
            norm_v = np.clip((val - VMIN) / (VMAX - VMIN), 0, 1)
            radius = 0.15 + 0.32 * norm_v   # 0.15 → 0.47 data units
            color  = cmap(norm_v)
            circ   = plt.Circle((j, i), radius, color=color, alpha=0.92,
                                 zorder=3, linewidth=0)
            ax.add_patch(circ)

    ax.set_xticks(range(n_met))
    ax.set_xticklabels([])
    ax.set_yticks(range(n_sites))
    ax.set_yticklabels([])
    ax.set_xlim(-0.5, n_met - 0.5)
    ax.set_ylim(-0.5, n_sites - 0.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title("Per-site LOSO performance  (LGBM, band-resolved PLI, 680 features)\n"
                 "circle size and colour ∝ score",
                 fontsize=9, style="italic", color="#444444", pad=8)

    fig.tight_layout()
    _save(fig, "B_site_performance.pdf")


# ── Figure C: SHAP × Network bar chart ────────────────────────────────────────

def fig_c_shap_network_bar():
    print("\n── C. SHAP × Network bar chart ────────────────────────────────────")

    df_shap = _load_shap_mean_abs()
    df_shap = df_shap[df_shap["network"] != "?"]

    # Sum mean |SHAP| per network
    net_sum = (df_shap.groupby("network")["mean_abs_shap"]
               .sum()
               .reindex(NETWORKS)
               .fillna(0)
               .sort_values(ascending=True))  # ascending for horizontal barh

    # Also compute per-band breakdown per network
    net_band = (df_shap.groupby(["network", "band"])["mean_abs_shap"]
                .sum()
                .unstack(fill_value=0)
                .reindex(index=net_sum.index, columns=BAND_ORDER, fill_value=0))

    n_nets  = len(net_sum)
    y_pos   = np.arange(n_nets)
    colors  = [NETWORK_COLORS.get(n, "#888888") for n in net_sum.index]

    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.8, n_nets * 0.52)),
                             gridspec_kw={"width_ratios": [1, 1.9]})

    # ── Panel 1: lollipop aggregated ─────────────────────────────────────────
    ax = axes[0]
    for i, (net, val, col) in enumerate(zip(net_sum.index, net_sum.values, colors)):
        if i % 2 == 0:
            ax.axhspan(i - 0.46, i + 0.46, color="#F5F5F5", zorder=0)
        ax.plot([0, val], [i, i], color=col, lw=2.3,
                solid_capstyle="round", alpha=0.88, zorder=2)
        ax.scatter([val], [i], color=col, s=70, zorder=4,
                   edgecolors="white", linewidths=0.9)
        ax.text(val + net_sum.max() * 0.03, i, f"{val:.2f}",
                va="center", fontsize=8, color=col, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(net_sum.index, fontsize=9)
    for ytick, col in zip(ax.get_yticklabels(), colors):
        ytick.set_color(col)
        ytick.set_fontweight("bold")

    ax.set_xlabel("Σ mean |SHAP|", fontsize=9)
    ax.set_title("Total SHAP\nper Yeo-7 network",
                 fontsize=9, style="italic", color="#444444")
    ax.set_xlim(-net_sum.max() * 0.03, net_sum.max() * 1.28)
    ax.set_ylim(-0.6, n_nets - 0.4)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(left=False, length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.15, color="#CCCCCC", linewidth=0.7, linestyle="--")

    # ── Panel 2: stacked bar by frequency band ───────────────────────────────
    BAND_PALETTE = {
        "delta":   "#37306B",
        "theta":   "#1565C0",
        "alpha_0": "#0277BD",
        "alpha_1": "#00838F",
        "alpha_2": "#00695C",
        "beta_0":  "#2E7D32",
        "beta_1":  "#558B2F",
        "beta_2":  "#F9A825",
        "beta_3":  "#E65100",
        "gamma":   "#B71C1C",
    }
    ax2 = axes[1]
    bottom = np.zeros(n_nets)

    # Alternating row backgrounds (same y-order as left panel)
    for i in range(n_nets):
        if i % 2 == 0:
            ax2.axhspan(i - 0.46, i + 0.46, color="#F5F5F5", zorder=0)

    for band in BAND_ORDER:
        vals = net_band[band].values
        ax2.barh(y_pos, vals, left=bottom,
                 color=BAND_PALETTE.get(band, "#888888"),
                 label=BAND_LABELS.get(band, band),
                 edgecolor="white", linewidth=0.25, height=0.58, zorder=2)
        bottom += vals

    # Total label at end of each bar
    for i, tot in enumerate(bottom):
        ax2.text(tot + net_sum.max() * 0.015, i, f"{tot:.2f}",
                 va="center", fontsize=7.5, color="#333333")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(net_sum.index, fontsize=9)
    for ytick, col in zip(ax2.get_yticklabels(), colors):
        ytick.set_color(col)
        ytick.set_fontweight("bold")

    ax2.set_xlabel("Σ mean |SHAP|", fontsize=9)
    ax2.set_title("SHAP by frequency band\nper Yeo-7 network",
                  fontsize=9, style="italic", color="#444444")
    ax2.set_xlim(-net_sum.max() * 0.02, bottom.max() * 1.22)
    ax2.set_ylim(-0.6, n_nets - 0.4)

    for spine in ["top", "right", "left"]:
        ax2.spines[spine].set_visible(False)
    ax2.spines["bottom"].set_color("#CCCCCC")
    ax2.tick_params(left=False, length=3)
    ax2.set_axisbelow(True)
    ax2.grid(axis="x", alpha=0.15, color="#CCCCCC", linewidth=0.7, linestyle="--")
    ax2.legend(title="Band", fontsize=7, title_fontsize=7.5,
               bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False,
               prop={"style": "italic", "size": 7}, ncol=1)

    fig.tight_layout()
    _save(fig, "C_shap_network_bar.pdf")


# ── Figure D: Brain surface — script-11 style ─────────────────────────────────

def fig_d_brain_surface():
    print("\n── D. Brain surface — SHAP parcellation map ───────────────────────")
    try:
        import mne
        import matplotlib.colors as mcolors
        from mne.viz import Brain

        df_shap = _load_shap_mean_abs()

        # Per (roi, hemi): mean over bands → separate lh/rh SHAP values
        roi_hemi_mean = (df_shap.groupby(["roi", "hemi"])["mean_abs_shap"].mean())

        fs_dir       = Path(mne.datasets.fetch_fsaverage(verbose=False))
        subjects_dir = str(fs_dir.parent)
        labels = mne.read_labels_from_annot(
            "fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False
        )
        labels = labels[:-1]  # drop "unknown" (last entry)

        # Build metric_vals aligned with label list
        metric_vals = np.zeros(len(labels))
        for i, lbl in enumerate(labels):
            m = re.match(r'^(.+)-(lh|rh)$', lbl.name)
            if m:
                roi, hemi = m.group(1), m.group(2)
                try:
                    metric_vals[i] = roi_hemi_mean.loc[(roi, hemi)]
                except KeyError:
                    pass

        palette = sns.color_palette("ch:start=.2,rot=-.3", n_colors=256)
        colors_hex = np.array([mcolors.to_hex(c) for c in palette])

        # Robust vmax: 98th percentile of non-zero values (outlier parsorbitalis)
        nonzero = metric_vals[metric_vals > 0]
        vmax = float(np.percentile(nonzero, 98)) if len(nonzero) else 1.0
        vmin = 0.0
        # Threshold: regions below 30th percentile of non-zero values show as cortex
        threshold = float(np.percentile(nonzero, 30)) if len(nonzero) else 0.0
        clipped = np.clip(metric_vals, vmin, vmax)
        norm = (clipped - vmin) / (vmax - vmin + 1e-12)
        label_colors = colors_hex[np.round(norm * 255).astype(int)]

        brain_kw = dict(
            subject="fsaverage",
            subjects_dir=subjects_dir,
            surf="inflated",
            background="white",
            cortex=["#c8c4bc", "#c8c4bc"],
        )

        def _render(hemi, view):
            brain = Brain(hemi=hemi, views=view, **brain_kw)
            for lbl, color, val in zip(labels, label_colors, metric_vals):
                if lbl.hemi == hemi:
                    if val < threshold:
                        continue  # let gray cortex show for low-SHAP regions
                    brain.add_label(lbl, hemi=hemi, color=color,
                                    borders=False, alpha=0.90)
            brain.add_annotation("aparc", borders=True, color="white")
            img = brain.screenshot()
            brain.close()
            nw = (img != 255).any(axis=-1)
            return img[nw.any(axis=1)][:, nw.any(axis=0)]

        view_configs = [
            ("lh", "lateral"),  ("rh", "lateral"),
            ("lh", "medial"),   ("rh", "medial"),
        ]
        view_titles = ["LH lateral", "RH lateral", "LH medial", "RH medial"]
        imgs = [_render(h, v) for h, v in view_configs]

        fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        fig.subplots_adjust(hspace=0.03, wspace=0.03)
        for ax, img in zip(axes.flat, imgs):
            ax.imshow(img)
            ax.axis("off")

        sm = plt.cm.ScalarMappable(
            cmap=mcolors.ListedColormap(palette),
            norm=mcolors.Normalize(vmin=vmin, vmax=vmax),
        )
        cbar = fig.colorbar(sm, ax=axes, orientation="horizontal",
                            fraction=0.04, pad=0.06, shrink=0.45)
        cbar.set_label("Mean |SHAP| (avg over frequency bands, per hemisphere)", fontsize=9)
        cbar.set_ticks([vmin, vmax])
        cbar.set_ticklabels([f"{vmin:.3g}", f"{vmax:.3g}"])

        fig.suptitle(
            "SHAP importance projected onto fsaverage cortical surface\n"
            "(Desikan–Killiany parcellation — colour shows mean |SHAP| per ROI × hemisphere)",
            fontsize=9, y=1.005,
        )
        _save(fig, "D_brain_surface.pdf", dpi=150)

    except Exception as e:
        print(f"  Brain surface render failed ({type(e).__name__}: {e})")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("25_paper_neuro_figures.py")
    print("=" * 65)

    fig_a_normative_quality()
    fig_a2_zscore_asymmetry()
    fig_b2_calibration()
    fig_b_shap_top12()
    fig_b_shap_beeswarm()
    fig_b_site_performance()
    fig_c_shap_network_bar()
    fig_d_brain_surface()

    print("\n✓ Done — all figures in:", FIGURES_DIR)
