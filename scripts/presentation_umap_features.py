#!/usr/bin/env python3
"""Generate a 3-panel UMAP figure colored by wave area, age, and post-extraction hours."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import run_phase_0
from src.utils.logging_utils import set_seed
from src.features.feature_matrix import build_feature_matrix
from src.features.feature_subsets import ALL_FEATURES
from src.features.normalization import normalize_for_embedding

SEED = 42
DPI = 300
SAVE_DIR = Path("figures/exploratory/clustering")

def main():
    set_seed(SEED)
    cfg = load_config()
    df = run_phase_0(cfg)

    # Build feature matrix and UMAP embedding
    X, feature_names, valid_idx = build_feature_matrix(df, ALL_FEATURES)
    X_embed, _ = normalize_for_embedding(X)
    df_valid = df.iloc[valid_idx].reset_index(drop=True)

    print(f"Running UMAP on {X_embed.shape[0]} waves, {X_embed.shape[1]} features...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED)
    emb = reducer.fit_transform(X_embed)

    # Subsample for plotting (too many points = slow + overplotted)
    rng = np.random.default_rng(SEED)
    n_plot = min(15000, len(emb))
    idx = rng.choice(len(emb), n_plot, replace=False)
    idx = np.sort(idx)

    e = emb[idx]
    ages = df_valid["age"].values[idx]
    areas = df_valid["wave_area"].values[idx]
    post_ext = df_valid["post_extraction_hours"].values[idx]

    # ── Figure ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    s = 3
    alpha = 0.4

    # Panel A: Wave Area (log scale)
    ax = axes[0]
    log_area = np.log10(np.clip(areas, 1e-3, None))
    vmin, vmax = np.nanpercentile(log_area, [2, 98])
    sc = ax.scatter(e[:, 0], e[:, 1], s=s, alpha=alpha, c=log_area,
                    cmap="viridis", vmin=vmin, vmax=vmax,
                    edgecolors="none", rasterized=True)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label(r"log$_{10}$(Area, mm$^2$)", fontsize=10)
    ax.set_title("Wave Area", fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)

    # Panel B: Age
    ax = axes[1]
    age_colors = {5: "#1f77b4", 7: "#ff7f0e", 8: "#2ca02c", 9: "#d62728", 10: "#9467bd"}
    for age in sorted(age_colors.keys()):
        m = ages == age
        ax.scatter(e[m, 0], e[m, 1], s=s, alpha=alpha, color=age_colors[age],
                   edgecolors="none", rasterized=True, label=f"P{age}")
    ax.legend(fontsize=9, markerscale=5, loc="upper right", framealpha=0.9)
    ax.set_title("Age", fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)

    # Panel C: Post-Extraction Hours
    ax = axes[2]
    vmin, vmax = np.nanpercentile(post_ext[np.isfinite(post_ext)], [2, 98])
    sc = ax.scatter(e[:, 0], e[:, 1], s=s, alpha=alpha, c=post_ext,
                    cmap="plasma", vmin=vmin, vmax=vmax,
                    edgecolors="none", rasterized=True)
    cbar = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
    cbar.set_label("Hours Post-Extraction", fontsize=10)
    ax.set_title("Post-Extraction Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)

    fig.suptitle("UMAP Embedding Colored by Wave Properties", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    out = SAVE_DIR / "umap_feature_panels.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"Saved → {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
