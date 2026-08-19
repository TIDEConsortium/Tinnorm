"""
Band-resolved SHAP cortical surface maps for supplement.

For each of the 10 canonical frequency bands, projects mean |SHAP| per ROI
onto the fsaverage inflated surface (Desikan–Killiany parcellation).

Layout: 2 rows × 5 columns, one panel per band (delta → gamma).
Each panel shows LH lateral (left) and RH lateral (right) concatenated.
Colour scale is normalised per band to the 98th percentile of non-zero
values, so within-band spatial patterns are maximally visible.
A secondary global-magnitude indicator (panel background tint) encodes
the overall SHAP mass per band relative to the dominant band (theta).

Saves:
  results/figures/32_band_shap_surface/band_shap_surface.pdf

Run from src/:  python 32_band_shap_surface.py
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
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────────

TINNORM_DIR = Path("/Volumes/Extreme_SSD/payam_data/Tinnorm")
TABLES_DIR  = TINNORM_DIR / "results" / "tables"
FIGURES_DIR = TINNORM_DIR / "results" / "figures" / "32_band_shap_surface"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

ROI_TO_NETWORK = {
    "bankssts": "VAN", "caudalanteriorcingulate": "DMN",
    "caudalmiddlefrontal": "DAN", "cuneus": "VIS", "entorhinal": "LIM",
    "frontalpole": "LIM", "fusiform": "VAN", "inferiorparietal": "VAN",
    "inferiortemporal": "VIS", "insula": "VAN", "isthmuscingulate": "DMN",
    "lateraloccipital": "VIS", "lateralorbitofrontal": "FPN",
    "lingual": "VIS", "medialorbitofrontal": "DMN", "middletemporal": "VAN",
    "paracentral": "SMN", "parahippocampal": "LIM", "parsopercularis": "FPN",
    "parsorbitalis": "FPN", "parstriangularis": "FPN", "pericalcarine": "VIS",
    "postcentral": "SMN", "posteriorcingulate": "DMN", "precentral": "SMN",
    "precuneus": "DMN", "rostralanteriorcingulate": "DMN",
    "rostralmiddlefrontal": "FPN", "superiorfrontal": "FPN",
    "superiorparietal": "DAN", "superiortemporal": "SMN",
    "supramarginal": "VAN", "temporalpole": "LIM", "transversetemporal": "SMN",
}

BANDS = ["delta", "theta", "alpha_0", "alpha_1", "alpha_2",
         "beta_0",  "beta_1",  "beta_2",  "beta_3",  "gamma"]

BAND_LABELS = {
    "delta":   "δ  (1–3 Hz)",
    "theta":   "θ  (4–8 Hz)",
    "alpha_0": "α₀ (8–10 Hz)",
    "alpha_1": "α₁ (10–12 Hz)",
    "alpha_2": "α₂ (12–15 Hz)",
    "beta_0":  "β₀ (15–20 Hz)",
    "beta_1":  "β₁ (20–25 Hz)",
    "beta_2":  "β₂ (25–30 Hz)",
    "beta_3":  "β₃ (30–35 Hz)",
    "gamma":   "γ  (35–45 Hz)",
}

# Cubehelix palette for brain colouring (pale → vivid warm-yellow)
_PALETTE = sns.color_palette("ch:start=.2,rot=-.3", n_colors=256)
_COLORS_HEX = np.array([mcolors.to_hex(c) for c in _PALETTE])
_CMAP = mcolors.ListedColormap(_PALETTE)


# ── Data ───────────────────────────────────────────────────────────────────────

def load_shap() -> pd.DataFrame:
    df = pd.read_csv(TABLES_DIR / "shap_mean_abs.csv")
    pattern = re.compile(r'^(.+)-(lh|rh)_(.+)$')
    rows = []
    for _, r in df.iterrows():
        m = pattern.match(str(r["feature"]))
        if m:
            rows.append({
                "roi":           m.group(1),
                "hemi":          m.group(2),
                "band":          m.group(3),
                "mean_abs_shap": float(r["mean_abs_shap"]),
            })
    return pd.DataFrame(rows)


# ── Brain rendering ────────────────────────────────────────────────────────────

def _build_metric(df_band: pd.DataFrame, labels, vmax: float) -> tuple:
    """Map per-(roi,hemi) SHAP values onto label list; return (metric_vals, colors)."""
    lookup = df_band.set_index(["roi", "hemi"])["mean_abs_shap"].to_dict()
    metric_vals = np.zeros(len(labels))
    for i, lbl in enumerate(labels):
        m = re.match(r'^(.+)-(lh|rh)$', lbl.name)
        if m:
            key = (m.group(1), m.group(2))
            metric_vals[i] = lookup.get(key, 0.0)

    clipped = np.clip(metric_vals, 0, vmax)
    norm = clipped / (vmax + 1e-12)
    colors = _COLORS_HEX[np.round(norm * 255).astype(int)]
    return metric_vals, colors


def render_band(band: str, df_shap: pd.DataFrame, labels,
                subjects_dir: str, brain_kw: dict,
                threshold_pct: int = 30) -> np.ndarray:
    """
    Render LH lateral and RH lateral screenshots for one band.
    Returns a single image: [LH | RH] concatenated horizontally.
    """
    from mne.viz import Brain

    df_b = df_shap[df_shap["band"] == band].copy()
    # Per-ROI × hemi: already one value per combination; take mean if duplicated
    df_b = df_b.groupby(["roi", "hemi"])["mean_abs_shap"].mean().reset_index()

    nonzero = df_b["mean_abs_shap"][df_b["mean_abs_shap"] > 0].values
    vmax      = float(np.percentile(nonzero, 98)) if len(nonzero) else 1.0
    threshold = float(np.percentile(nonzero, threshold_pct)) if len(nonzero) else 0.0

    metric_vals, label_colors = _build_metric(df_b, labels, vmax)

    imgs = []
    for hemi in ("lh", "rh"):
        brain = Brain(hemi=hemi, views="lateral", **brain_kw)
        for lbl, color, val in zip(labels, label_colors, metric_vals):
            if lbl.hemi == hemi and val >= threshold:
                brain.add_label(lbl, hemi=hemi, color=color,
                                borders=False, alpha=0.92)
        brain.add_annotation("aparc", borders=True, color="white")
        img = brain.screenshot()
        brain.close()
        # Tight-crop whitespace
        nw = (img != 255).any(axis=-1)
        rows_ok = nw.any(axis=1)
        cols_ok = nw.any(axis=0)
        if rows_ok.any() and cols_ok.any():
            img = img[rows_ok][:, cols_ok]
        imgs.append(img)

    # Pad to same height before horizontal concatenation
    h = max(i.shape[0] for i in imgs)
    padded = []
    for img in imgs:
        pad = h - img.shape[0]
        top, bot = pad // 2, pad - pad // 2
        padded.append(np.pad(img, ((top, bot), (0, 0), (0, 0)),
                             constant_values=255))
    combined = np.concatenate(padded, axis=1)
    return combined, vmax


# ── Main figure ────────────────────────────────────────────────────────────────

def main():
    try:
        import mne
        from mne.viz import Brain
    except ImportError:
        print("MNE not available — cannot render brain surfaces.")
        return

    print("Loading SHAP data …")
    df_shap = load_shap()

    print("Fetching fsaverage …")
    fs_dir       = Path(mne.datasets.fetch_fsaverage(verbose=False))
    subjects_dir = str(fs_dir.parent)
    labels = mne.read_labels_from_annot(
        "fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False
    )
    labels = [l for l in labels if not l.name.startswith("unknown")]

    brain_kw = dict(
        subject="fsaverage",
        subjects_dir=subjects_dir,
        surf="inflated",
        background="white",
        cortex=["#d4cfc8", "#d4cfc8"],
        size=(700, 520),
    )

    # Global SHAP mass per band (sum over all ROIs) — used for background tint
    band_mass = {b: df_shap[df_shap["band"] == b]["mean_abs_shap"].sum()
                 for b in BANDS}
    max_mass = max(band_mass.values()) or 1.0

    # Render all bands
    print("Rendering brain surfaces …")
    band_imgs = {}
    for band in BANDS:
        print(f"  {band} …", end=" ", flush=True)
        try:
            img, vmax = render_band(band, df_shap, labels,
                                    subjects_dir, brain_kw)
            band_imgs[band] = (img, vmax)
            print("done")
        except Exception as e:
            print(f"FAILED ({e})")
            band_imgs[band] = None

    # ── Save one PDF per band ─────────────────────────────────────────────────
    for band in BANDS:
        entry = band_imgs.get(band)
        if entry is None:
            continue
        img, vmax = entry

        w_in = img.shape[1] / 150
        h_in = img.shape[0] / 150

        fig = plt.figure(figsize=(w_in, h_in + 0.55))
        fig.patch.set_facecolor("white")

        # Brain image — leave room at bottom for colorbar
        ax_img = fig.add_axes([0.0, 0.14, 1.0, 0.86])
        ax_img.imshow(img)
        ax_img.axis("off")

        # Colorbar
        ax_cb = fig.add_axes([0.15, 0.04, 0.70, 0.07])
        sm = plt.cm.ScalarMappable(
            cmap=_CMAP,
            norm=mcolors.Normalize(vmin=0, vmax=vmax),
        )
        sm.set_array([])
        cb = fig.colorbar(sm, cax=ax_cb, orientation="horizontal")
        cb.set_ticks([0, vmax / 2, vmax])
        cb.set_ticklabels(["0", f"{vmax/2:.3f}", f"{vmax:.3f}"], fontsize=8)
        cb.set_label("Mean |SHAP|  (colour scale: 0 – 98th pct per band)",
                     fontsize=8, labelpad=3)

        out = FIGURES_DIR / f"shap_surface_{band}.pdf"
        fig.savefig(out, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"  Saved → {out.name}  (vmax={vmax:.4f})")


if __name__ == "__main__":
    main()
