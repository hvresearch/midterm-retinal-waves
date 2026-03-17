#!/usr/bin/env python3
"""Analyze whether T-PHATE with hours_from_birth timestamps organizes by
developmental age rather than post-extraction hours.

Compares T-PHATE (developmental time) vs plain PHATE on:
  - Circular-linear correlations with age, hours_from_birth, post_extraction_hours
  - Spearman correlations of embedding axes with metadata
  - Per-recording centroid ordering
  - Variance decomposition (feature vs temporal contribution)
  - Between/within age variance ratio (ANOVA F-statistic)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import run_phase_0
from src.features.feature_matrix import build_feature_matrix
from src.features.feature_subsets import ALL_FEATURES
from src.features.normalization import normalize_for_embedding
from src.utils.logging_utils import set_seed
from src.models.tphate import subsample_and_embed

# ---------------------------------------------------------------------------
TRUNCATIONS = {
    "P5_M_L_27": 23, "P7_M_R_54": 43, "P8_M_L_21": 17, "P9_M_L_18": 12.5,
}
EXCLUDED = {"P5_M_L_9", "P11_F_R_6", "P12_F_L_9", "P12_F_L_12"}
SELECTED = [
    "P5_M_L_42", "P5_M_L_27", "P7_F_L_48", "P7_M_R_54", "P8_M_L_21",
    "P9_M_L_18", "P9_M_R_24", "P9_M_R_36", "P9_M_L_6", "P10_M_L_27", "P10_M_R_15",
]
AGE_COLORS = {5: "#6A0DAD", 7: "#1F77B4", 8: "#2CA02C", 9: "#FF7F0E", 10: "#D62728"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def circular_linear_correlation(theta, x):
    """Circular-linear correlation (Mardia & Jupp, 2000)."""
    n = len(theta)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    r_xc = np.corrcoef(x, cos_t)[0, 1]
    r_xs = np.corrcoef(x, sin_t)[0, 1]
    r_cs = np.corrcoef(cos_t, sin_t)[0, 1]
    r_cl_sq = (r_xc**2 + r_xs**2 - 2 * r_xc * r_xs * r_cs) / (1 - r_cs**2)
    r_cl = np.sqrt(np.clip(r_cl_sq, 0, 1))
    chi2 = n * r_cl_sq
    p_value = 1 - stats.chi2.cdf(chi2, df=2)
    return r_cl, p_value


def compute_polar_from_embedding(emb):
    """Convert 2D embedding to polar coordinates from centroid."""
    cx, cy = emb[:, 0].mean(), emb[:, 1].mean()
    dx, dy = emb[:, 0] - cx, emb[:, 1] - cy
    theta = np.arctan2(dy, dx)
    r = np.sqrt(dx**2 + dy**2)
    return theta, r, cx, cy


def anova_f_statistic(embedding, groups):
    """Between-group / within-group variance ratio (1-way ANOVA F) on embedding dim 1."""
    unique_groups = np.unique(groups)
    overall_mean = embedding[:, 0].mean()
    ss_between = 0.0
    ss_within = 0.0
    for g in unique_groups:
        mask = groups == g
        group_vals = embedding[mask, 0]
        n_g = len(group_vals)
        group_mean = group_vals.mean()
        ss_between += n_g * (group_mean - overall_mean) ** 2
        ss_within += np.sum((group_vals - group_mean) ** 2)
    k = len(unique_groups)
    n = len(groups)
    f_stat = (ss_between / (k - 1)) / (ss_within / (n - k))
    return f_stat


def anova_f_2d(embedding, groups):
    """Multivariate-style F: sum of per-dimension F-stats for 2D embedding."""
    f1 = anova_f_statistic(embedding, groups)
    f2 = anova_f_statistic(embedding[:, ::-1], groups)  # flip so dim2 is first
    return f1, f2, f1 + f2


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    cfg = load_config()
    set_seed(cfg.seed)

    # --- Load and truncate ---
    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)
    df_full = run_phase_0(cfg)
    df_full = df_full.sort_values(["batch_id", "wave_start"]).reset_index(drop=True)
    available = set(df_full["batch_id"].unique())
    selected = [s for s in SELECTED if s in available]
    print(f"Selected {len(selected)} of {len(available)} available recordings")

    df_sel = df_full[df_full["batch_id"].isin(selected)].copy()
    df_trunc = df_sel.copy()
    for bid, trunc_h in TRUNCATIONS.items():
        mask = (df_trunc["batch_id"] == bid) & (df_trunc["post_extraction_hours"] > trunc_h)
        n_removed = mask.sum()
        if n_removed > 0:
            df_trunc = df_trunc[~mask]
            print(f"  {bid}: removed {n_removed} waves (>{trunc_h}h)")
    df_trunc = df_trunc.reset_index(drop=True)
    print(f"Total: {len(df_sel):,} -> {len(df_trunc):,} waves")

    # --- Build features ---
    X, feature_names, valid_idx = build_feature_matrix(df_trunc, ALL_FEATURES)
    df_valid = df_trunc.loc[valid_idx].reset_index(drop=True)
    X_norm, scaler = normalize_for_embedding(X)

    ages = df_valid["age"].values
    peh = df_valid["post_extraction_hours"].values
    batch_ids = df_valid["batch_id"].values
    hfb = df_valid["hours_from_birth"].values  # developmental time

    print(f"Feature matrix: {X_norm.shape[0]:,} waves x {X_norm.shape[1]} features")
    print(f"hours_from_birth range: {hfb.min():.1f} - {hfb.max():.1f}")

    # =======================================================================
    # 1. Run T-PHATE (hours_from_birth) and plain PHATE
    # =======================================================================
    print("\n" + "=" * 70)
    print("RUNNING T-PHATE (tau=1.0, timestamps=hours_from_birth)")
    print("=" * 70)
    tphate_emb, tphate_idx = subsample_and_embed(
        X_norm, timestamps=hfb, method="tphate",
        max_samples=15000, knn=15, tau=1.0, random_state=42,
    )
    print(f"T-PHATE embedding: {tphate_emb.shape}")

    print("\nRUNNING PHATE (no temporal weighting)")
    phate_emb, phate_idx = subsample_and_embed(
        X_norm, method="phate",
        max_samples=15000, knn=15, random_state=42,
    )
    print(f"PHATE embedding: {phate_emb.shape}")

    # Subsampled metadata
    ages_tp = ages[tphate_idx]
    peh_tp = peh[tphate_idx]
    hfb_tp = hfb[tphate_idx]
    bids_tp = batch_ids[tphate_idx]

    ages_ph = ages[phate_idx]
    peh_ph = peh[phate_idx]
    hfb_ph = hfb[phate_idx]
    bids_ph = batch_ids[phate_idx]

    # =======================================================================
    # 2. Correlations
    # =======================================================================
    print("\n" + "=" * 70)
    print("CORRELATION ANALYSIS")
    print("=" * 70)

    # --- 2a: Circular-linear correlations ---
    theta_tp, r_tp, cx_tp, cy_tp = compute_polar_from_embedding(tphate_emb)
    theta_ph, r_ph, cx_ph, cy_ph = compute_polar_from_embedding(phate_emb)

    print("\n--- Circular-linear correlations (angle from centroid vs variable) ---")
    cl_results = {}
    for name, theta, meta_dict in [
        ("T-PHATE", theta_tp, {"hours_from_birth": hfb_tp, "age": ages_tp.astype(float), "post_extraction_hours": peh_tp}),
        ("PHATE", theta_ph, {"hours_from_birth": hfb_ph, "age": ages_ph.astype(float), "post_extraction_hours": peh_ph}),
    ]:
        print(f"\n  {name}:")
        for var_name, var_vals in meta_dict.items():
            r_cl, p_cl = circular_linear_correlation(theta, var_vals)
            cl_results[(name, var_name)] = (r_cl, p_cl)
            print(f"    theta vs {var_name:<25s}: r_cl = {r_cl:.4f}, p = {p_cl:.2e}")

    # --- 2b: Spearman correlations ---
    print("\n--- Spearman correlations (embedding axes vs variables) ---")
    spearman_results = {}
    for name, emb, meta_dict in [
        ("T-PHATE", tphate_emb, {"hours_from_birth": hfb_tp, "age": ages_tp.astype(float), "post_extraction_hours": peh_tp}),
        ("PHATE", phate_emb, {"hours_from_birth": hfb_ph, "age": ages_ph.astype(float), "post_extraction_hours": peh_ph}),
    ]:
        print(f"\n  {name}:")
        for var_name, var_vals in meta_dict.items():
            rho1, p1 = stats.spearmanr(emb[:, 0], var_vals)
            rho2, p2 = stats.spearmanr(emb[:, 1], var_vals)
            spearman_results[(name, var_name)] = {"dim1": (rho1, p1), "dim2": (rho2, p2)}
            print(f"    Dim1 vs {var_name:<25s}: rho = {rho1:+.4f}, p = {p1:.2e}")
            print(f"    Dim2 vs {var_name:<25s}: rho = {rho2:+.4f}, p = {p2:.2e}")

    # =======================================================================
    # 3. Per-recording centroids — do they order by age?
    # =======================================================================
    print("\n" + "=" * 70)
    print("PER-RECORDING CENTROIDS IN T-PHATE SPACE")
    print("=" * 70)
    rec_centroids = []
    print(f"\n{'Recording':<18} {'Age':>4} {'N':>6} {'TPHATE1':>10} {'TPHATE2':>10} {'mean_hfb':>10} {'mean_peh':>10}")
    print("-" * 80)
    for bid in sorted(set(bids_tp)):
        mask = bids_tp == bid
        age_val = int(bid.split("_")[0][1:])
        n_pts = mask.sum()
        c1, c2 = tphate_emb[mask, 0].mean(), tphate_emb[mask, 1].mean()
        mhfb = hfb_tp[mask].mean()
        mpeh = peh_tp[mask].mean()
        rec_centroids.append({"recording": bid, "age": age_val, "n": n_pts,
                              "tphate1": c1, "tphate2": c2, "mean_hfb": mhfb, "mean_peh": mpeh})
        print(f"{bid:<18} P{age_val:>2} {n_pts:>6} {c1:>10.4f} {c2:>10.4f} {mhfb:>10.1f} {mpeh:>10.1f}")

    rec_df = pd.DataFrame(rec_centroids)
    # Spearman of centroid position vs age
    rho_c1_age, p_c1_age = stats.spearmanr(rec_df["age"], rec_df["tphate1"])
    rho_c2_age, p_c2_age = stats.spearmanr(rec_df["age"], rec_df["tphate2"])
    rho_c1_hfb, p_c1_hfb = stats.spearmanr(rec_df["mean_hfb"], rec_df["tphate1"])
    print(f"\nCentroid TPHATE1 vs age: rho = {rho_c1_age:+.4f}, p = {p_c1_age:.4f}")
    print(f"Centroid TPHATE2 vs age: rho = {rho_c2_age:+.4f}, p = {p_c2_age:.4f}")
    print(f"Centroid TPHATE1 vs mean_hfb: rho = {rho_c1_hfb:+.4f}, p = {p_c1_hfb:.4f}")

    # =======================================================================
    # 4. Variance decomposition of T-PHATE distance matrix
    # =======================================================================
    print("\n" + "=" * 70)
    print("VARIANCE DECOMPOSITION OF T-PHATE DISTANCE MATRIX")
    print("=" * 70)
    from sklearn.decomposition import PCA as PCA_sk

    # Reconstruct the combined distance matrix for T-PHATE subsample
    n_pca = min(50, X_norm.shape[1])
    pca_model = PCA_sk(n_components=n_pca, random_state=42)
    X_pca_all = pca_model.fit_transform(X_norm)
    X_sub = X_pca_all[tphate_idx]
    hfb_sub = hfb[tphate_idx]

    print("Computing pairwise distances (feature + temporal)...")
    feat_dist = squareform(pdist(X_sub, metric="euclidean"))
    feat_max = feat_dist.max()
    if feat_max > 0:
        feat_dist_norm = feat_dist / feat_max

    ts = hfb_sub.astype(np.float64)
    temp_dist = np.abs(ts[:, None] - ts[None, :])
    temp_max = temp_dist.max()
    if temp_max > 0:
        temp_dist_norm = temp_dist / temp_max

    tau = 1.0
    combined = feat_dist_norm + tau * temp_dist_norm

    # Variance of each component in the combined distance matrix
    # (use upper triangle only)
    triu_idx = np.triu_indices_from(combined, k=1)
    feat_vals = feat_dist_norm[triu_idx]
    temp_vals = temp_dist_norm[triu_idx]
    comb_vals = combined[triu_idx]

    var_feat = np.var(feat_vals)
    var_temp = np.var(temp_vals)
    var_comb = np.var(comb_vals)

    # Correlation between feature and temporal distances
    corr_ft, p_ft = stats.pearsonr(feat_vals, temp_vals)

    print(f"  Variance of feature distances:  {var_feat:.6f}")
    print(f"  Variance of temporal distances:  {var_temp:.6f}")
    print(f"  Variance of combined distances:  {var_comb:.6f}")
    print(f"  Feature contribution: {var_feat / var_comb:.1%}")
    print(f"  Temporal contribution: {tau**2 * var_temp / var_comb:.1%}")
    print(f"  Cross-term (2*tau*cov): {(var_comb - var_feat - tau**2 * var_temp) / var_comb:.1%}")
    print(f"  Pearson corr(feat_dist, temp_dist): r = {corr_ft:.4f}, p = {p_ft:.2e}")

    # Also: what fraction of combined dist variance is explained by temporal alone?
    # R-squared: regress combined on temporal
    from numpy.polynomial.polynomial import polyfit
    slope, intercept = np.polyfit(temp_vals, comb_vals, 1)
    predicted = slope * temp_vals + intercept
    ss_res = np.sum((comb_vals - predicted) ** 2)
    ss_tot = np.sum((comb_vals - comb_vals.mean()) ** 2)
    r_sq_temp = 1 - ss_res / ss_tot
    print(f"  R^2 of combined ~ temporal: {r_sq_temp:.4f}")

    # Same for feature
    slope_f, intercept_f = np.polyfit(feat_vals, comb_vals, 1)
    predicted_f = slope_f * feat_vals + intercept_f
    ss_res_f = np.sum((comb_vals - predicted_f) ** 2)
    r_sq_feat = 1 - ss_res_f / ss_tot
    print(f"  R^2 of combined ~ feature:  {r_sq_feat:.4f}")

    # =======================================================================
    # 5. Between/within age variance ratio (ANOVA F-statistic)
    # =======================================================================
    print("\n" + "=" * 70)
    print("AGE SEPARATION: BETWEEN/WITHIN VARIANCE (ANOVA F)")
    print("=" * 70)

    f1_tp, f2_tp, f_total_tp = anova_f_2d(tphate_emb, ages_tp)
    f1_ph, f2_ph, f_total_ph = anova_f_2d(phate_emb, ages_ph)

    print(f"\n  T-PHATE (hours_from_birth):")
    print(f"    F(dim1) = {f1_tp:.1f}, F(dim2) = {f2_tp:.1f}, F(total) = {f_total_tp:.1f}")
    print(f"  PHATE:")
    print(f"    F(dim1) = {f1_ph:.1f}, F(dim2) = {f2_ph:.1f}, F(total) = {f_total_ph:.1f}")
    print(f"\n  T-PHATE / PHATE F-ratio: {f_total_tp / f_total_ph:.2f}x")
    if f_total_tp > f_total_ph:
        print("  -> T-PHATE separates ages BETTER than plain PHATE")
    else:
        print("  -> Plain PHATE separates ages BETTER than T-PHATE")

    # Also compute actual 1-way ANOVA p-values
    age_groups_tp = [tphate_emb[ages_tp == a, 0] for a in sorted(np.unique(ages_tp))]
    age_groups_ph = [phate_emb[ages_ph == a, 0] for a in sorted(np.unique(ages_ph))]
    f_anova_tp, p_anova_tp = stats.f_oneway(*age_groups_tp)
    f_anova_ph, p_anova_ph = stats.f_oneway(*age_groups_ph)
    print(f"\n  scipy 1-way ANOVA on dim1:")
    print(f"    T-PHATE: F = {f_anova_tp:.1f}, p = {p_anova_tp:.2e}")
    print(f"    PHATE:   F = {f_anova_ph:.1f}, p = {p_anova_ph:.2e}")

    # =======================================================================
    # 6. Figure
    # =======================================================================
    print("\n" + "=" * 70)
    print("GENERATING FIGURE")
    print("=" * 70)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # --- Top-left: T-PHATE colored by age (categorical) ---
    ax = axes[0, 0]
    for age_val in sorted(AGE_COLORS.keys()):
        mask = ages_tp == age_val
        if mask.any():
            ax.scatter(tphate_emb[mask, 0], tphate_emb[mask, 1],
                       c=AGE_COLORS[age_val], s=3, alpha=0.4,
                       label=f"P{age_val}", rasterized=True)
    ax.legend(markerscale=4, fontsize=9, loc="best")
    r_cl_age_tp = cl_results[("T-PHATE", "age")][0]
    ax.set_title(f"T-PHATE (hours_from_birth) — by Age\n"
                 f"Circ-lin(age): r={r_cl_age_tp:.3f} | "
                 f"F(age)={f_total_tp:.0f}",
                 fontsize=10)
    ax.set_xlabel("T-PHATE 1")
    ax.set_ylabel("T-PHATE 2")

    # --- Top-right: T-PHATE colored by hours_from_birth (continuous) ---
    ax = axes[0, 1]
    sc = ax.scatter(tphate_emb[:, 0], tphate_emb[:, 1], c=hfb_tp,
                    cmap="viridis", s=3, alpha=0.4, rasterized=True)
    plt.colorbar(sc, ax=ax, label="Hours from birth")
    rho_hfb = spearman_results[("T-PHATE", "hours_from_birth")]
    ax.set_title(f"T-PHATE (hours_from_birth) — by Dev. Time\n"
                 f"Spearman D1: {rho_hfb['dim1'][0]:+.3f}, D2: {rho_hfb['dim2'][0]:+.3f}",
                 fontsize=10)
    ax.set_xlabel("T-PHATE 1")
    ax.set_ylabel("T-PHATE 2")

    # --- Bottom-left: PHATE colored by age (categorical) ---
    ax = axes[1, 0]
    for age_val in sorted(AGE_COLORS.keys()):
        mask = ages_ph == age_val
        if mask.any():
            ax.scatter(phate_emb[mask, 0], phate_emb[mask, 1],
                       c=AGE_COLORS[age_val], s=3, alpha=0.4,
                       label=f"P{age_val}", rasterized=True)
    ax.legend(markerscale=4, fontsize=9, loc="best")
    r_cl_age_ph = cl_results[("PHATE", "age")][0]
    ax.set_title(f"PHATE — by Age\n"
                 f"Circ-lin(age): r={r_cl_age_ph:.3f} | "
                 f"F(age)={f_total_ph:.0f}",
                 fontsize=10)
    ax.set_xlabel("PHATE 1")
    ax.set_ylabel("PHATE 2")

    # --- Bottom-right: PHATE colored by hours_from_birth (continuous) ---
    ax = axes[1, 1]
    sc = ax.scatter(phate_emb[:, 0], phate_emb[:, 1], c=hfb_ph,
                    cmap="viridis", s=3, alpha=0.4, rasterized=True)
    plt.colorbar(sc, ax=ax, label="Hours from birth")
    rho_hfb_ph = spearman_results[("PHATE", "hours_from_birth")]
    ax.set_title(f"PHATE — by Dev. Time\n"
                 f"Spearman D1: {rho_hfb_ph['dim1'][0]:+.3f}, D2: {rho_hfb_ph['dim2'][0]:+.3f}",
                 fontsize=10)
    ax.set_xlabel("PHATE 1")
    ax.set_ylabel("PHATE 2")

    fig.suptitle("T-PHATE (developmental time) vs PHATE: Age Separation Comparison",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = Path("/Users/henryvolkmann/MATLAB-Drive/Projects/Research/LongTermRecording/"
                    "figures/exploratory/tphate_developmental.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigure saved: {out_path}")

    # =======================================================================
    # SUMMARY
    # =======================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\nKey question: Does T-PHATE with developmental time separate ages better than PHATE?")
    print(f"  T-PHATE ANOVA F(age, 2D): {f_total_tp:.1f}")
    print(f"  PHATE   ANOVA F(age, 2D): {f_total_ph:.1f}")
    print(f"  Ratio: {f_total_tp / f_total_ph:.2f}x")
    print()
    print(f"Circular-linear correlations (theta vs ...):")
    for method in ["T-PHATE", "PHATE"]:
        for var in ["hours_from_birth", "age", "post_extraction_hours"]:
            r, p = cl_results[(method, var)]
            print(f"  {method:>10s} theta vs {var:<25s}: r_cl = {r:.4f}, p = {p:.2e}")
    print()
    print(f"Variance decomposition (T-PHATE distance matrix with hours_from_birth):")
    print(f"  Feature contribution:  {var_feat / var_comb:.1%}")
    print(f"  Temporal contribution: {tau**2 * var_temp / var_comb:.1%}")
    print(f"  R^2(combined ~ temporal): {r_sq_temp:.4f}")
    print(f"  R^2(combined ~ feature):  {r_sq_feat:.4f}")


if __name__ == "__main__":
    main()
