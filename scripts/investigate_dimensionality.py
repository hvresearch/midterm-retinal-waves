#!/usr/bin/env python3
"""Deep investigation of the dimensionality decrease across development.

Addresses TODO #2 concerns:
  1. Bootstrap resampling to equal N — is the trend robust to sample size?
  2. Per-age (not just per-stage) dimensionality — where does the drop happen?
  3. Feature-wise variance per age — are some features going constant?
  4. Scree plots side-by-side per stage — where do eigenvalue curves diverge?
  5. Per-feature correlation matrices — do features become more correlated?

Output: figures + JSON to data/processed/output/dimensionality_investigation/
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import run_phase_0, run_phase_1
from src.models.dimensionality import intrinsic_dimensionality_participation_ratio
from src.utils.logging_utils import get_logger, set_seed

AGE_ORDER = [5, 7, 8, 9, 10]
AGE_LABELS = ["P5", "P7", "P8", "P9", "P10"]
AGE_COLORS = {5: "#1f77b4", 7: "#ff7f0e", 8: "#d62728", 9: "#2ca02c", 10: "#9467bd"}
STAGE_COLORS = {"Stage II": "#1f77b4", "Transition": "#ff7f0e", "Stage III": "#2ca02c"}

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "output" / "dimensionality_investigation"


def participation_ratio(X):
    """Compute participation ratio from data matrix."""
    return intrinsic_dimensionality_participation_ratio(X)


def broken_stick_dim(X):
    """Broken stick model for PCA component selection."""
    pca = PCA()
    pca.fit(X)
    ev = pca.explained_variance_ratio_
    d = len(ev)
    bs = np.array([np.sum(1.0 / np.arange(k + 1, d + 1)) / d for k in range(d)])
    return int(max(1, np.sum(ev > bs)))


def two_nn_dim(X):
    """Two-NN estimator."""
    from scipy.spatial.distance import cdist
    n = len(X)
    r1 = np.zeros(n)
    r2 = np.zeros(n)
    batch = 500
    for i in range(0, n, batch):
        dists = cdist(X[i:i+batch], X)
        dists.sort(axis=1)
        end = min(batch, n - i)
        r1[i:i+end] = dists[:end, 1]
        r2[i:i+end] = dists[:end, 2]
    valid = r1 > 1e-10
    r1, r2 = r1[valid], r2[valid]
    mu = r2 / r1
    mu = mu[mu > 1.0]
    if len(mu) < 10:
        return np.nan
    return float(len(mu) / np.sum(np.log(mu)))


# =============================================================================
# Analysis functions
# =============================================================================

def bootstrap_pr(X_per_group, group_names, n_boot=1000, seed=42):
    """Bootstrap PR to equal N across groups, return CIs.

    X_per_group: dict of group_name -> feature matrix
    """
    rng = np.random.default_rng(seed)
    min_n = min(len(v) for v in X_per_group.values())

    results = {name: [] for name in group_names}

    for b in range(n_boot):
        for name in group_names:
            X = X_per_group[name]
            idx = rng.choice(len(X), min_n, replace=True)
            pr = participation_ratio(X[idx])
            results[name].append(pr)

    summary = {}
    for name in group_names:
        vals = np.array(results[name])
        summary[name] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "ci_lo": float(np.percentile(vals, 2.5)),
            "ci_hi": float(np.percentile(vals, 97.5)),
            "std": float(np.std(vals)),
            "n_subsampled": min_n,
        }
    return summary, results


def compute_feature_variance_per_group(X_per_group, feature_names, group_names):
    """Compute per-feature variance in each group."""
    result = {}
    for name in group_names:
        X = X_per_group[name]
        variances = np.var(X, axis=0)
        result[name] = {fn: float(v) for fn, v in zip(feature_names, variances)}
    return result


def compute_correlation_strength_per_group(X_per_group, feature_names, group_names):
    """Compute mean absolute pairwise correlation in each group."""
    result = {}
    for name in group_names:
        X = X_per_group[name]
        corr = np.corrcoef(X.T)
        np.fill_diagonal(corr, 0)
        mean_abs_corr = float(np.mean(np.abs(corr)))
        max_abs_corr = float(np.max(np.abs(corr)))
        result[name] = {
            "mean_abs_correlation": mean_abs_corr,
            "max_abs_correlation": max_abs_corr,
        }
    return result


def compute_scree_per_group(X_per_group, group_names):
    """Compute PCA scree (explained variance ratios) per group."""
    result = {}
    for name in group_names:
        pca = PCA()
        pca.fit(X_per_group[name])
        result[name] = pca.explained_variance_ratio_.tolist()
    return result


# =============================================================================
# Plotting
# =============================================================================

def plot_bootstrap_pr(bootstrap_summary, bootstrap_raw, group_names, colors, title_suffix=""):
    """Violin + CI plot of bootstrapped PR values."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Bootstrapped Participation Ratio{title_suffix}", fontsize=14, fontweight="bold")

    # Left: violin plot
    ax = axes[0]
    data = [bootstrap_raw[name] for name in group_names]
    parts = ax.violinplot(data, positions=range(len(group_names)), showmedians=True, showextrema=False)
    for i, pc in enumerate(parts['bodies']):
        color = colors.get(group_names[i], "gray")
        pc.set_facecolor(color)
        pc.set_alpha(0.6)
    parts['cmedians'].set_color('black')

    # Add CI lines
    for i, name in enumerate(group_names):
        s = bootstrap_summary[name]
        ax.plot([i, i], [s["ci_lo"], s["ci_hi"]], color="black", linewidth=3, alpha=0.7)
        ax.plot(i, s["mean"], "ko", markersize=8)
        ax.text(i, s["ci_hi"] + 0.05, f'{s["mean"]:.2f}\n[{s["ci_lo"]:.2f}, {s["ci_hi"]:.2f}]',
                ha="center", fontsize=8, va="bottom")

    ax.set_xticks(range(len(group_names)))
    ax.set_xticklabels(group_names, fontsize=10)
    ax.set_ylabel("Participation Ratio")
    ax.set_title(f"Bootstrap Distribution (n={bootstrap_summary[group_names[0]]['n_subsampled']} per group, 1000 resamples)")

    # Right: developmental trend with CIs
    ax = axes[1]
    means = [bootstrap_summary[name]["mean"] for name in group_names]
    ci_lo = [bootstrap_summary[name]["ci_lo"] for name in group_names]
    ci_hi = [bootstrap_summary[name]["ci_hi"] for name in group_names]

    ax.fill_between(range(len(group_names)), ci_lo, ci_hi, alpha=0.2, color="steelblue")
    ax.plot(range(len(group_names)), means, "o-", color="steelblue", linewidth=2, markersize=10)

    for i, name in enumerate(group_names):
        ax.text(i, means[i] + 0.1, f"{means[i]:.2f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(range(len(group_names)))
    ax.set_xticklabels(group_names, fontsize=10)
    ax.set_ylabel("Participation Ratio")
    ax.set_title("Developmental Trend (mean + 95% CI)")

    # Check if CIs overlap
    overlap_note = ""
    for i in range(len(group_names) - 1):
        if ci_hi[i] < ci_lo[i+1]:
            overlap_note += f"{group_names[i]} vs {group_names[i+1]}: NON-overlapping CIs (significant)\n"
        else:
            overlap_note += f"{group_names[i]} vs {group_names[i+1]}: overlapping CIs\n"
    ax.text(0.02, 0.02, overlap_note, transform=ax.transAxes, fontsize=8,
            verticalalignment="bottom", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_scree_comparison(scree_data, group_names, colors, title_suffix=""):
    """Side-by-side scree plots."""
    fig, axes = plt.subplots(1, len(group_names), figsize=(5 * len(group_names), 5), sharey=True)
    fig.suptitle(f"PCA Scree Plots{title_suffix}", fontsize=14, fontweight="bold")

    if len(group_names) == 1:
        axes = [axes]

    n_show = 12
    for i, name in enumerate(group_names):
        ax = axes[i]
        ev = scree_data[name][:n_show]
        color = colors.get(name, "gray")

        ax.bar(range(1, len(ev) + 1), ev, color=color, edgecolor="black", alpha=0.7)
        ax.plot(range(1, len(ev) + 1), np.cumsum(ev), "ko-", markersize=5, linewidth=1.5)

        # Mark 90% threshold
        cumvar = np.cumsum(ev)
        n90 = int(np.searchsorted(cumvar, 0.90) + 1)
        ax.axhline(y=0, color="gray", linewidth=0.5)
        ax.axvline(x=n90 + 0.5, color="red", linestyle="--", alpha=0.7, label=f"90% at PC{n90}")

        ax.set_xlabel("Principal Component")
        if i == 0:
            ax.set_ylabel("Explained Variance Ratio")
        n_waves = f" (n={len(scree_data[name])}d)"  # d = features
        ax.set_title(f"{name}")
        ax.legend(fontsize=8)

        # Annotate top 3 eigenvalues
        for j in range(min(3, len(ev))):
            ax.text(j + 1, ev[j] + 0.005, f"{ev[j]:.3f}", ha="center", fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_feature_variance(var_data, feature_names, group_names, colors, title_suffix=""):
    """Heatmap of per-feature variance across groups."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"Feature Variance Across Development{title_suffix}", fontsize=14, fontweight="bold")

    # Build matrix: features x groups
    mat = np.array([[var_data[name][fn] for name in group_names] for fn in feature_names])

    # Left: heatmap
    ax = axes[0]
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(group_names)))
    ax.set_xticklabels(group_names, fontsize=9)
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names, fontsize=8)
    for i in range(len(feature_names)):
        for j in range(len(group_names)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Variance (z-scored features)")
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Right: ratio (last group / first group)
    ax = axes[1]
    first_var = mat[:, 0]
    last_var = mat[:, -1]
    ratio = last_var / np.maximum(first_var, 1e-6)

    sorted_idx = np.argsort(ratio)
    y = range(len(feature_names))
    bars = ax.barh(y, ratio[sorted_idx], color=["red" if r < 0.8 else "steelblue" if r < 1.2 else "green"
                                                  for r in ratio[sorted_idx]],
                   edgecolor="black", alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([feature_names[i] for i in sorted_idx], fontsize=8)
    ax.axvline(x=1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel(f"Variance Ratio ({group_names[-1]} / {group_names[0]})")
    ax.set_title("Which features change variance?")

    # Annotate
    for i, idx in enumerate(sorted_idx):
        ax.text(ratio[idx] + 0.02, i, f"{ratio[idx]:.2f}", va="center", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_correlation_matrices(X_per_group, feature_names, group_names, colors, title_suffix=""):
    """Per-group correlation matrices side by side."""
    n = len(group_names)
    fig, axes = plt.subplots(1, n + 1, figsize=(5 * (n + 1), 5))
    fig.suptitle(f"Feature Correlation Matrices{title_suffix}", fontsize=14, fontweight="bold")

    corr_mats = {}
    for i, name in enumerate(group_names):
        ax = axes[i]
        corr = np.corrcoef(X_per_group[name].T)
        corr_mats[name] = corr
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(feature_names)))
        ax.set_yticks(range(len(feature_names)))
        ax.set_xticklabels(feature_names, fontsize=6, rotation=90)
        ax.set_yticklabels(feature_names, fontsize=6)
        ax.set_title(name)

    # Last panel: difference (last - first)
    ax = axes[-1]
    diff = corr_mats[group_names[-1]] - corr_mats[group_names[0]]
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(len(feature_names)))
    ax.set_yticks(range(len(feature_names)))
    ax.set_xticklabels(feature_names, fontsize=6, rotation=90)
    ax.set_yticklabels(feature_names, fontsize=6)
    ax.set_title(f"Difference\n({group_names[-1]} - {group_names[0]})")
    plt.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_per_age_dimensions(per_age_dims, methods=None):
    """Per-age dimensionality trend (every postnatal day, not grouped by stage)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Intrinsic Dimensionality Per Postnatal Day", fontsize=14, fontweight="bold")

    if methods is None:
        methods = ["pr", "broken_stick", "two_nn"]

    method_labels = {"pr": "Participation Ratio", "broken_stick": "Broken Stick", "two_nn": "Two-NN"}
    method_colors = {"pr": "#1f77b4", "broken_stick": "#d62728", "two_nn": "#2ca02c"}

    # Left: line plot
    ax = axes[0]
    for method in methods:
        vals = [per_age_dims[age].get(method, np.nan) for age in AGE_ORDER]
        ax.plot(range(len(AGE_ORDER)), vals, "o-", color=method_colors.get(method, "gray"),
                linewidth=2, markersize=10, label=method_labels.get(method, method))
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v + 0.1, f"{v:.1f}", ha="center", fontsize=9)

    ax.set_xticks(range(len(AGE_ORDER)))
    ax.set_xticklabels(AGE_LABELS, fontsize=11)
    ax.set_xlabel("Postnatal Day")
    ax.set_ylabel("Estimated Dimension")
    ax.set_title("Raw Estimates (Full Sample Per Age)")
    ax.legend(fontsize=9)

    # Right: sample size bar
    ax = axes[1]
    n_per_age = [per_age_dims[age].get("n_waves", 0) for age in AGE_ORDER]
    ax.bar(range(len(AGE_ORDER)), n_per_age, color=[AGE_COLORS[a] for a in AGE_ORDER],
           edgecolor="black", alpha=0.7)
    for i, n in enumerate(n_per_age):
        ax.text(i, n + 100, str(n), ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(AGE_ORDER)))
    ax.set_xticklabels(AGE_LABELS, fontsize=11)
    ax.set_xlabel("Postnatal Day")
    ax.set_ylabel("Number of Waves")
    ax.set_title("Sample Size Per Age")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_correlation_strength_trend(corr_strength, group_names, colors, title_suffix=""):
    """Plot mean absolute correlation across development."""
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(f"Inter-Feature Correlation Strength{title_suffix}", fontsize=14, fontweight="bold")

    means = [corr_strength[name]["mean_abs_correlation"] for name in group_names]
    bar_colors = [colors.get(name, "gray") for name in group_names]

    ax.bar(range(len(group_names)), means, color=bar_colors, edgecolor="black", alpha=0.7)
    for i, v in enumerate(means):
        ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_xticks(range(len(group_names)))
    ax.set_xticklabels(group_names, fontsize=10)
    ax.set_ylabel("Mean |r| (pairwise feature correlation)")
    ax.set_title("Higher = more redundancy between features = lower effective dimensionality")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# =============================================================================
# Main
# =============================================================================

def main():
    cfg = load_config()
    set_seed(cfg.seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DIMENSIONALITY DECREASE — DEEP INVESTIGATION")
    print("=" * 60)

    # Load data
    print("\n[1/8] Loading data...")
    df = run_phase_0(cfg)
    phase1 = run_phase_1(df, cfg)
    X_embed = phase1["X_embed"]
    df_valid = phase1["df_valid"]
    feature_names = phase1["feature_names"]
    print(f"  {X_embed.shape[0]} waves, {X_embed.shape[1]} features")
    print(f"  Features: {feature_names}")

    results = {"n_waves": len(df_valid), "n_features": len(feature_names),
               "features": list(feature_names)}

    # ── Per-stage data ──
    stage_groups = {}
    stage_names_ordered = ["Stage II", "Transition", "Stage III"]
    stage_map = {2.0: "Stage II", 2.5: "Transition", 3.0: "Stage III"}

    for stage_val, stage_name in stage_map.items():
        mask = df_valid["transition_stage"] == stage_val
        stage_groups[stage_name] = X_embed[mask.values]

    print(f"\n  Stage sample sizes:")
    for name in stage_names_ordered:
        print(f"    {name}: {len(stage_groups[name])}")

    # ── Per-age data ──
    age_groups = {}
    for age in AGE_ORDER:
        mask = df_valid["age"] == age
        age_groups[age] = X_embed[mask.values]

    print(f"\n  Per-age sample sizes:")
    for age in AGE_ORDER:
        print(f"    P{age}: {len(age_groups[age])}")

    # ── 2. Bootstrap PR by stage ──
    print("\n[2/8] Bootstrap PR by stage (1000 resamples, equal N)...")
    boot_stage_summary, boot_stage_raw = bootstrap_pr(
        stage_groups, stage_names_ordered, n_boot=1000)
    results["bootstrap_by_stage"] = boot_stage_summary

    for name in stage_names_ordered:
        s = boot_stage_summary[name]
        print(f"  {name}: PR = {s['mean']:.2f} [{s['ci_lo']:.2f}, {s['ci_hi']:.2f}]")

    # ── 3. Bootstrap PR by age ──
    print("\n[3/8] Bootstrap PR by age (1000 resamples, equal N)...")
    age_groups_labeled = {f"P{a}": age_groups[a] for a in AGE_ORDER}
    boot_age_summary, boot_age_raw = bootstrap_pr(
        age_groups_labeled, AGE_LABELS, n_boot=1000)
    results["bootstrap_by_age"] = boot_age_summary

    for label in AGE_LABELS:
        s = boot_age_summary[label]
        print(f"  {label}: PR = {s['mean']:.2f} [{s['ci_lo']:.2f}, {s['ci_hi']:.2f}]")

    # ── 4. Per-age raw dimensionality (multiple methods) ──
    print("\n[4/8] Computing per-age dimensionality (3 methods)...")
    per_age_dims = {}
    for age in AGE_ORDER:
        X_age = age_groups[age]
        n_sub = min(3000, len(X_age))
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_age), n_sub, replace=False) if len(X_age) > n_sub else np.arange(len(X_age))

        pr = participation_ratio(X_age)
        bs = broken_stick_dim(X_age)
        tnn = two_nn_dim(X_age[idx])

        per_age_dims[age] = {"pr": pr, "broken_stick": bs, "two_nn": tnn, "n_waves": len(X_age)}
        print(f"  P{age} (n={len(X_age)}): PR={pr:.2f}, BS={bs}, 2NN={tnn:.2f}")

    results["per_age_dimensions"] = {f"P{a}": v for a, v in per_age_dims.items()}

    # ── 5. Feature variance per age ──
    print("\n[5/8] Computing feature variance per age...")
    var_by_age = compute_feature_variance_per_group(age_groups_labeled, feature_names, AGE_LABELS)
    results["feature_variance_by_age"] = var_by_age

    # Flag features with big variance changes
    for fn in feature_names:
        p5_var = var_by_age["P5"][fn]
        p10_var = var_by_age["P10"][fn]
        ratio = p10_var / max(p5_var, 1e-6)
        if ratio < 0.5 or ratio > 2.0:
            print(f"  {fn}: P5 var={p5_var:.3f} → P10 var={p10_var:.3f} (ratio={ratio:.2f}) ***")

    # ── 6. Correlation strength ──
    print("\n[6/8] Computing inter-feature correlation strength...")
    corr_by_stage = compute_correlation_strength_per_group(stage_groups, feature_names, stage_names_ordered)
    corr_by_age = compute_correlation_strength_per_group(age_groups_labeled, feature_names, AGE_LABELS)
    results["correlation_strength_by_stage"] = corr_by_stage
    results["correlation_strength_by_age"] = corr_by_age

    for name in stage_names_ordered:
        print(f"  {name}: mean |r| = {corr_by_stage[name]['mean_abs_correlation']:.4f}")
    print()
    for label in AGE_LABELS:
        print(f"  {label}: mean |r| = {corr_by_age[label]['mean_abs_correlation']:.4f}")

    # ── 7. Scree plots ──
    print("\n[7/8] Computing scree data...")
    scree_by_stage = compute_scree_per_group(stage_groups, stage_names_ordered)
    scree_by_age = compute_scree_per_group(age_groups_labeled, AGE_LABELS)

    # Store first 12 eigenvalues
    results["scree_by_stage"] = {k: v[:12] for k, v in scree_by_stage.items()}
    results["scree_by_age"] = {k: v[:12] for k, v in scree_by_age.items()}

    for name in stage_names_ordered:
        ev = scree_by_stage[name]
        n90 = int(np.searchsorted(np.cumsum(ev), 0.90) + 1)
        print(f"  {name}: PC1={ev[0]:.3f}, top3={sum(ev[:3]):.3f}, 90% at PC{n90}")

    # ── 8. Generate figures and PDF ──
    print("\n[8/8] Generating figures...")

    pdf_path = OUTPUT_DIR / "dimensionality_investigation_report.pdf"
    with PdfPages(pdf_path) as pdf:

        # Title page
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.5, 0.6, "Dimensionality Decrease\nAcross Development",
                 fontsize=28, ha="center", va="center", fontweight="bold")
        fig.text(0.5, 0.45, "Deep Investigation — Bootstrap Validation & Mechanistic Analysis",
                 fontsize=14, ha="center", va="center", color="gray")
        fig.text(0.5, 0.35, f"Dataset: {len(df_valid)} waves, {len(feature_names)} features, P5-P10",
                 fontsize=12, ha="center", va="center")
        fig.text(0.5, 0.25, "Key question: Is the dimensionality decrease robust,\n"
                 "or an artifact of sample size / feature variance?",
                 fontsize=11, ha="center", va="center", style="italic")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 1: Bootstrap PR by stage
        fig = plot_bootstrap_pr(boot_stage_summary, boot_stage_raw, stage_names_ordered, STAGE_COLORS,
                                title_suffix=" — By Developmental Stage")
        fig.savefig(OUTPUT_DIR / "bootstrap_pr_by_stage.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 2: Bootstrap PR by age
        age_colors_labeled = {f"P{a}": AGE_COLORS[a] for a in AGE_ORDER}
        fig = plot_bootstrap_pr(boot_age_summary, boot_age_raw, AGE_LABELS, age_colors_labeled,
                                title_suffix=" — By Postnatal Day")
        fig.savefig(OUTPUT_DIR / "bootstrap_pr_by_age.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 3: Per-age raw dimensionality
        fig = plot_per_age_dimensions(per_age_dims)
        fig.savefig(OUTPUT_DIR / "per_age_dimensions.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 4: Scree by stage
        fig = plot_scree_comparison(scree_by_stage, stage_names_ordered, STAGE_COLORS,
                                    title_suffix=" — By Developmental Stage")
        fig.savefig(OUTPUT_DIR / "scree_by_stage.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 5: Scree by age
        fig = plot_scree_comparison(scree_by_age, AGE_LABELS, age_colors_labeled,
                                    title_suffix=" — By Postnatal Day")
        fig.savefig(OUTPUT_DIR / "scree_by_age.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 6: Feature variance by age
        fig = plot_feature_variance(var_by_age, feature_names, AGE_LABELS, age_colors_labeled,
                                    title_suffix=" — By Postnatal Day")
        fig.savefig(OUTPUT_DIR / "feature_variance_by_age.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 7: Correlation matrices by stage
        fig = plot_correlation_matrices(stage_groups, feature_names, stage_names_ordered, STAGE_COLORS,
                                        title_suffix=" — By Developmental Stage")
        fig.savefig(OUTPUT_DIR / "correlation_matrices_by_stage.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Fig 8: Correlation strength trend
        fig = plot_correlation_strength_trend(corr_by_age, AGE_LABELS, age_colors_labeled,
                                              title_suffix=" — By Postnatal Day")
        fig.savefig(OUTPUT_DIR / "correlation_strength_by_age.png", dpi=300, bbox_inches="tight")
        pdf.savefig(fig, dpi=300)
        plt.close(fig)

        # Summary page
        fig = plt.figure(figsize=(11, 8.5))
        ax = fig.add_subplot(111)
        ax.axis("off")

        lines = []
        lines.append("DIMENSIONALITY INVESTIGATION — SUMMARY")
        lines.append("=" * 55)
        lines.append("")

        # Bootstrap stage results
        lines.append("1. BOOTSTRAP PR (equal N, 1000 resamples)")
        lines.append("-" * 55)
        lines.append(f"   Subsampled to N = {boot_stage_summary[stage_names_ordered[0]]['n_subsampled']} per group")
        for name in stage_names_ordered:
            s = boot_stage_summary[name]
            lines.append(f"   {name:15s}: {s['mean']:.2f} [{s['ci_lo']:.2f}, {s['ci_hi']:.2f}]")

        # Check significance
        s2 = boot_stage_summary["Stage II"]
        s3 = boot_stage_summary["Stage III"]
        if s2["ci_lo"] > s3["ci_hi"]:
            lines.append("   >> Stage II > Stage III: SIGNIFICANT (non-overlapping CIs)")
        else:
            lines.append("   >> Stage II vs Stage III: overlapping CIs (NOT significant)")

        lines.append("")
        lines.append("2. PER-AGE DIMENSIONALITY")
        lines.append("-" * 55)
        for age in AGE_ORDER:
            d = per_age_dims[age]
            lines.append(f"   P{age} (n={d['n_waves']:>5d}): PR={d['pr']:.2f}, BS={d['broken_stick']}, 2NN={d['two_nn']:.2f}")

        lines.append("")
        lines.append("3. INTER-FEATURE CORRELATION STRENGTH")
        lines.append("-" * 55)
        for label in AGE_LABELS:
            c = corr_by_age[label]
            lines.append(f"   {label}: mean|r| = {c['mean_abs_correlation']:.4f}")

        trend = corr_by_age["P10"]["mean_abs_correlation"] - corr_by_age["P5"]["mean_abs_correlation"]
        if trend > 0:
            lines.append(f"   >> Correlation INCREASES P5→P10 (+{trend:.4f})")
            lines.append("   >> = features become MORE redundant = lower dimensionality")
        else:
            lines.append(f"   >> Correlation DECREASES P5→P10 ({trend:.4f})")
            lines.append("   >> = features become LESS redundant")

        lines.append("")
        lines.append("4. CONCLUSION")
        lines.append("-" * 55)

        text = "\n".join(lines)
        ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=9,
                verticalalignment="top", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))

        pdf.savefig(fig, dpi=300)
        plt.close(fig)

    # Save results JSON
    results_path = OUTPUT_DIR / "dimensionality_investigation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nReport: {pdf_path}")
    print(f"Results: {results_path}")
    print(f"\nFigures in {OUTPUT_DIR}/:")
    for p in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
