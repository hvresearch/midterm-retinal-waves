#!/usr/bin/env python3
"""Generate a clean 2-panel figure: PHATE vs T-PHATE colored by age."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import run_phase_0
from src.utils.logging_utils import set_seed
from src.features.feature_matrix import build_feature_matrix
from src.features.feature_subsets import ALL_FEATURES
from src.features.normalization import normalize_for_embedding
from src.models.tphate import subsample_and_embed

SEED = 42
DPI = 300
SAVE_DIR = Path("figures/exploratory/clustering")

TRUNCATIONS = {
    "P5_M_L_27": 23, "P7_M_R_54": 43, "P8_M_L_21": 17, "P9_M_L_18": 12.5,
}
EXCLUDED = {"P5_M_L_9", "P11_F_R_6", "P12_F_L_9", "P12_F_L_12"}
AGE_COLORS = {5: "#1f77b4", 7: "#ff7f0e", 8: "#2ca02c", 9: "#d62728", 10: "#9467bd"}


def main():
    set_seed(SEED)
    cfg = load_config()
    df = run_phase_0(cfg)
    df = df.sort_values(["batch_id", "wave_start"]).reset_index(drop=True)

    # Select and truncate
    available = set(df["batch_id"].unique())
    selected = [b for b in df["batch_id"].unique() if b not in EXCLUDED]
    df_sel = df[df["batch_id"].isin(selected)].copy()
    for bid, trunc_h in TRUNCATIONS.items():
        mask = (df_sel["batch_id"] == bid) & (df_sel["post_extraction_hours"] > trunc_h)
        df_sel = df_sel[~mask]
    df_sel = df_sel.reset_index(drop=True)

    X, feature_names, valid_idx = build_feature_matrix(df_sel, ALL_FEATURES)
    df_valid = df_sel.iloc[valid_idx].reset_index(drop=True)
    X_norm, _ = normalize_for_embedding(X)

    ages = df_valid["age"].values
    hfb = df_valid["hours_from_birth"].values

    print("Running T-PHATE...")
    tphate_emb, tphate_idx = subsample_and_embed(
        X_norm, timestamps=hfb, method="tphate",
        max_samples=15000, knn=15, tau=1.0, random_state=SEED,
    )

    print("Running PHATE...")
    phate_emb, phate_idx = subsample_and_embed(
        X_norm, method="phate",
        max_samples=15000, knn=15, random_state=SEED,
    )

    ages_tp = ages[tphate_idx]
    ages_ph = ages[phate_idx]

    # 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    s = 4
    alpha = 0.4

    # Left: PHATE (no temporal info)
    for age in sorted(AGE_COLORS.keys()):
        m = ages_ph == age
        if m.any():
            ax1.scatter(phate_emb[m, 0], phate_emb[m, 1], s=s, alpha=alpha,
                        color=AGE_COLORS[age], edgecolors="none", rasterized=True,
                        label=f"P{age}")
    ax1.legend(fontsize=9, markerscale=5, loc="upper right", framealpha=0.9)
    ax1.set_title("PHATE (features only)", fontsize=14, fontweight="bold")
    ax1.set_xlabel("PHATE 1", fontsize=11)
    ax1.set_ylabel("PHATE 2", fontsize=11)
    ax1.tick_params(labelsize=9)

    # Right: T-PHATE (with developmental time)
    for age in sorted(AGE_COLORS.keys()):
        m = ages_tp == age
        if m.any():
            ax2.scatter(tphate_emb[m, 0], tphate_emb[m, 1], s=s, alpha=alpha,
                        color=AGE_COLORS[age], edgecolors="none", rasterized=True,
                        label=f"P{age}")
    ax2.legend(fontsize=9, markerscale=5, loc="upper right", framealpha=0.9)
    ax2.set_title("T-PHATE (features + developmental time)", fontsize=14, fontweight="bold")
    ax2.set_xlabel("T-PHATE 1", fontsize=11)
    ax2.set_ylabel("T-PHATE 2", fontsize=11)
    ax2.tick_params(labelsize=9)

    fig.tight_layout()

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    out = SAVE_DIR / "tphate_comparison.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"Saved -> {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
