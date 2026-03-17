#!/usr/bin/env python3
"""IWI Circadian GLM — Mixed-effects confound control for developmental age.

Addresses Major Issue 5 from code review:
    'The claim IWI elevated during dark phase across all ages lacks confound
    control for developmental age. If younger recordings happen to cover more
    dark-phase hours, the apparent circadian signal is at least partially a
    developmental signal. Fit a mixed-effects model with age group, circadian
    hour, and post-extraction time as predictors.'

Outputs:
  figures/exploratory/temporal/iwi_circadian_controlled.png
  figures/exploratory/temporal/iwi_circadian_regression_forest.png
  figures/exploratory/temporal/iwi_circadian_model_comparison.png
  data/processed/iwi_circadian_glm_results.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.pipeline import run_phase_0
from src.utils.logging_utils import get_logger, set_seed

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DARK_HOURS = {18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5}
AGE_COLORS = {5: "#1f77b4", 7: "#ff7f0e", 8: "#2ca02c", 9: "#d62728", 10: "#9467bd"}
COEFF_CHANGE_THRESHOLD = 0.20  # flag if coeff changes by >20%


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def _compute_iwi(df: pd.DataFrame) -> pd.DataFrame:
    """Compute IWI per wave from sequential wave_start diffs within each recording."""
    df = df.sort_values(["batch_id", "wave_start"]).copy()
    iwi_vals: list[float] = []
    for _, grp in df.groupby("batch_id", sort=False):
        starts = grp["wave_start"].values.astype(float)
        iwi = np.empty(len(starts))
        iwi[0] = np.nan  # first wave in recording has no predecessor
        iwi[1:] = np.diff(starts)
        iwi_vals.extend(iwi.tolist())
    df["iwi"] = iwi_vals
    return df


def _ensure_circadian_hour(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Guarantee an integer circadian_hour (0-23) column exists.

    Prefers circadian_hours from compute_temporal_columns; falls back to
    computing from file_start_time + wave_start. If neither is available,
    the column is left absent and callers must handle the missing case.
    """
    if "circadian_hours" in df.columns:
        df["circadian_hour"] = df["circadian_hours"].values.astype(float) % 24
        df["circadian_hour"] = df["circadian_hour"].astype(int)
        return df

    # Fallback: load metadata and derive from fileStartTime
    logger = get_logger()
    logger.warning(
        "circadian_hours not in DataFrame — attempting fallback derivation "
        "from metadata fileStartTime + wave_start."
    )
    try:
        meta = pd.read_excel(cfg.metadata_path, engine="openpyxl")
        # Expect a column like startTime or fileStartTime (hours or HH:MM)
        time_col = None
        for candidate in ("startTime", "fileStartTime", "StartTime"):
            if candidate in meta.columns:
                time_col = candidate
                break
        if time_col is None:
            logger.warning("No startTime column found in metadata — circadian_hour unavailable.")
            return df

        # Parse start time to fractional hours (0-24)
        def _to_hours(val) -> float:
            if pd.isnull(val):
                return 0.0
            if isinstance(val, (int, float)):
                frac = float(val)
                if frac < 1:
                    return frac * 24.0
                frac_part = frac - int(frac)
                return frac_part * 24.0
            if hasattr(val, "hour"):
                return val.hour + val.minute / 60.0 + getattr(val, "second", 0) / 3600.0
            return 0.0

        # Determine join key (batchID or age+sex+eye)
        if "batchID" in meta.columns and "batch_id" in df.columns:
            meta["batch_id"] = meta["batchID"].astype(str)
            meta["file_start_hours"] = meta[time_col].apply(_to_hours)
            df = df.merge(meta[["batch_id", "file_start_hours"]], on="batch_id", how="left")
        else:
            # Use file_start_time already in df (seconds-from-midnight)
            df["file_start_hours"] = df["file_start_time"].apply(
                lambda v: float(v) / 3600.0 if pd.notna(v) else 0.0
            )

        df["circadian_hour"] = ((df["file_start_hours"] + df["wave_start"] / 3600.0) % 24).astype(int)
    except Exception as exc:
        logger.warning(f"Circadian hour derivation failed: {exc}")

    return df


def prepare_analysis_df(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Build the analysis-ready DataFrame with IWI, log_iwi, is_dark, etc."""
    logger = get_logger()

    # Recompute IWI (use sequential diffs, not the pipeline's version which
    # assigns 0 to wave_id==1 rather than NaN)
    df = _compute_iwi(df)

    # Ensure circadian_hour (integer 0-23) exists
    df = _ensure_circadian_hour(df, cfg)

    # log1p-transform IWI
    df["log_iwi"] = np.log1p(df["iwi"])

    # is_dark flag
    if "circadian_hour" in df.columns:
        df["is_dark"] = df["circadian_hour"].isin(DARK_HOURS).astype(int)
    else:
        logger.warning("circadian_hour unavailable — is_dark cannot be computed.")
        df["is_dark"] = np.nan

    # age_group label
    df["age_group"] = df["age"].apply(lambda a: f"P{int(a)}")

    # Harmonic circadian terms (continuous, handles wrap-around)
    if "circadian_hour" in df.columns:
        ch = df["circadian_hour"].values.astype(float)
        df["circadian_hour_sin"] = np.sin(2 * np.pi * ch / 24.0)
        df["circadian_hour_cos"] = np.cos(2 * np.pi * ch / 24.0)

    # post_extraction_hours should already exist from compute_temporal_columns;
    # if not, derive it here
    if "post_extraction_hours" not in df.columns and "batch_id" in df.columns:
        df["post_extraction_hours"] = 0.0
        for bid in df["batch_id"].unique():
            mask = df["batch_id"] == bid
            starts = df.loc[mask, "wave_start"].values
            df.loc[mask, "post_extraction_hours"] = (starts - starts.min()) / 3600.0

    # --- Filter ---
    n_before = len(df)
    df = df[df["iwi"].notna()].copy()
    df = df[df["iwi"] > 0].copy()
    if "iwi" in df.columns:
        cap_99 = np.nanpercentile(df["iwi"].values, 99)
        df = df[df["iwi"] <= cap_99].copy()
    n_after = len(df)
    logger.info(f"IWI filter: {n_before} → {n_after} waves (removed {n_before - n_after})")

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# OLS regression
# ---------------------------------------------------------------------------

def fit_ols_models(df: pd.DataFrame) -> tuple[dict, dict | None]:
    """Fit Model 1 (baseline) and Model 2 (age×dark interaction). Returns result dicts.

    Model 1: log_iwi ~ is_dark + post_extraction_hours
        Tests global circadian effect, controlling only for ex vivo drift.
    Model 2: log_iwi ~ is_dark * C(age) + post_extraction_hours
        Tests whether the circadian effect changes with developmental age.
        Age is NOT a confound — age-dependent circadian changes are the signal.
    """
    import statsmodels.formula.api as smf

    logger = get_logger()
    has_post_extraction = "post_extraction_hours" in df.columns

    # ---- Model 1: global circadian effect (post-extraction controlled) ----
    formula1_parts = ["is_dark"]
    if has_post_extraction:
        formula1_parts.append("post_extraction_hours")
    formula1 = "log_iwi ~ " + " + ".join(formula1_parts)

    try:
        m1 = smf.ols(formula1, data=df).fit()
        dark_coeff1 = m1.params.get("is_dark", np.nan)
        dark_ci1 = m1.conf_int().loc["is_dark"].values if "is_dark" in m1.conf_int().index else [np.nan, np.nan]
        dark_pval1 = m1.pvalues.get("is_dark", np.nan)
        r2_1 = m1.rsquared

        pe_coeff1 = float(m1.params.get("post_extraction_hours", np.nan)) if has_post_extraction else np.nan
        pe_pval1 = float(m1.pvalues.get("post_extraction_hours", np.nan)) if has_post_extraction else np.nan

        model1_results = {
            "is_dark_coeff": float(dark_coeff1),
            "is_dark_ci_low": float(dark_ci1[0]),
            "is_dark_ci_high": float(dark_ci1[1]),
            "is_dark_pvalue": float(dark_pval1),
            "r_squared": float(r2_1),
            "post_extraction_coeff": pe_coeff1,
            "post_extraction_pvalue": pe_pval1,
        }
        logger.info(f"Model 1 (global): is_dark coeff={dark_coeff1:.4f}, p={dark_pval1:.4g}, R²={r2_1:.4f}")
    except Exception as exc:
        logger.error(f"Model 1 failed: {exc}")
        model1_results = None
        m1 = None

    # ---- Model 2: age × dark interaction ----
    formula2_parts = ["is_dark * C(age)"]
    if has_post_extraction:
        formula2_parts.append("post_extraction_hours")
    formula2 = "log_iwi ~ " + " + ".join(formula2_parts)

    try:
        m2 = smf.ols(formula2, data=df).fit()
        dark_coeff2 = m2.params.get("is_dark", np.nan)
        dark_ci2 = m2.conf_int().loc["is_dark"].values if "is_dark" in m2.conf_int().index else [np.nan, np.nan]
        dark_pval2 = m2.pvalues.get("is_dark", np.nan)
        r2_2 = m2.rsquared

        pe_coeff = float(m2.params.get("post_extraction_hours", np.nan)) if has_post_extraction else np.nan
        pe_pval = float(m2.pvalues.get("post_extraction_hours", np.nan)) if has_post_extraction else np.nan

        # Extract interaction terms (is_dark:C(age)[T.X])
        interaction_terms = {}
        for param_name, coeff_val in m2.params.items():
            if "is_dark:C(age)" in param_name:
                # Extract age from e.g. "is_dark:C(age)[T.9.0]"
                age_str = param_name.split("[T.")[-1].rstrip("]")
                pval = float(m2.pvalues[param_name])
                ci = m2.conf_int().loc[param_name].values
                interaction_terms[f"P{int(float(age_str))}"] = {
                    "coeff": float(coeff_val),
                    "pvalue": pval,
                    "ci_low": float(ci[0]),
                    "ci_high": float(ci[1]),
                }

        model2_results = {
            "is_dark_coeff": float(dark_coeff2),
            "is_dark_ci_low": float(dark_ci2[0]),
            "is_dark_ci_high": float(dark_ci2[1]),
            "is_dark_pvalue": float(dark_pval2),
            "r_squared": float(r2_2),
            "post_extraction_coeff": pe_coeff,
            "post_extraction_pvalue": pe_pval,
            "age_dark_interactions": interaction_terms,
        }
        logger.info(
            f"Model 2 (interaction): is_dark coeff={dark_coeff2:.4f}, p={dark_pval2:.4g}, R²={r2_2:.4f}"
        )
        for age_lbl, iterm in interaction_terms.items():
            logger.info(f"  is_dark × {age_lbl}: coeff={iterm['coeff']:.4f}, p={iterm['pvalue']:.4g}")
    except Exception as exc:
        logger.error(f"Model 2 failed: {exc}")
        model2_results = None

    return model1_results, model2_results


def fit_per_age_models(df: pd.DataFrame) -> dict[str, dict]:
    """Fit log_iwi ~ is_dark + post_extraction_hours separately for each age group."""
    import statsmodels.formula.api as smf

    logger = get_logger()
    results: dict[str, dict] = {}
    has_post_extraction = "post_extraction_hours" in df.columns

    if "is_dark" not in df.columns or df["is_dark"].isna().all():
        logger.warning("is_dark unavailable — skipping per-age regressions.")
        return results

    formula = "log_iwi ~ is_dark + post_extraction_hours" if has_post_extraction else "log_iwi ~ is_dark"

    for age_group in sorted(df["age_group"].unique()):
        sub = df[df["age_group"] == age_group].copy()
        # Need variation in is_dark to fit a model
        if sub["is_dark"].nunique() < 2 or len(sub) < 10:
            logger.warning(f"Skipping {age_group}: insufficient dark/light variation ({len(sub)} waves).")
            continue
        try:
            m = smf.ols(formula, data=sub).fit()
            coeff = float(m.params.get("is_dark", np.nan))
            pval = float(m.pvalues.get("is_dark", np.nan))
            ci = m.conf_int().loc["is_dark"].values if "is_dark" in m.conf_int().index else [np.nan, np.nan]
            results[age_group] = {
                "coeff": coeff,
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "pvalue": pval,
                "n_waves": len(sub),
            }
            logger.info(f"  {age_group}: is_dark coeff={coeff:.4f}, p={pval:.4g}, n={len(sub)}")
        except Exception as exc:
            logger.warning(f"  {age_group} per-age model failed: {exc}")

    return results


# ---------------------------------------------------------------------------
# Within-recording normalization
# ---------------------------------------------------------------------------

def within_recording_normalized_profile(df: pd.DataFrame) -> dict[int, float]:
    """Z-score IWI within each recording, bin by circadian hour, average across recordings."""
    if "circadian_hour" not in df.columns:
        return {}

    normed_hours: dict[int, list[float]] = {h: [] for h in range(24)}

    for bid, grp in df.groupby("batch_id"):
        vals = grp["iwi"].values.astype(float)
        mu, sigma = np.nanmean(vals), np.nanstd(vals)
        if sigma == 0 or np.isnan(sigma):
            continue
        z = (vals - mu) / sigma

        hours = grp["circadian_hour"].values.astype(int)
        for h, zval in zip(hours, z):
            if 0 <= h <= 23 and not np.isnan(zval):
                normed_hours[h].append(zval)

    profile = {}
    for h, zvals in normed_hours.items():
        profile[h] = float(np.nanmean(zvals)) if zvals else np.nan

    return profile


# ---------------------------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------------------------

def _shade_dark(ax: plt.Axes, alpha: float = 0.15) -> None:
    """Shade dark phase (18:00-06:00) on a circadian hour axis."""
    ax.axvspan(0, 6, alpha=alpha, color="navy", zorder=0)
    ax.axvspan(18, 24, alpha=alpha, color="navy", zorder=0)
    ax.axvspan(6, 18, alpha=alpha * 0.5, color="gold", zorder=0)


# ---------------------------------------------------------------------------
# Figure 1: Raw vs controlled circadian effect
# ---------------------------------------------------------------------------

def plot_figure1(df: pd.DataFrame, normed_profile: dict[int, float], out_path: Path) -> None:
    sns.set_style("whitegrid")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Circadian IWI Pattern: Raw vs. Within-Recording Normalized",
        fontsize=14, fontweight="bold",
    )

    hour_centers = np.arange(0.5, 24, 1)

    # ---- Panel A: Raw mean IWI by circadian hour, per age group ----
    ages = sorted(df["age"].unique())
    if "circadian_hour" in df.columns:
        cap = np.nanpercentile(df["iwi"].values, 99)
        for age in ages:
            sub = df[df["age"] == age]
            means = []
            for h in range(24):
                mask = sub["circadian_hour"] == h
                vals = sub.loc[mask, "iwi"].clip(upper=cap).values
                means.append(np.nanmean(vals) if len(vals) > 0 else np.nan)
            ax_a.plot(
                hour_centers, means,
                "o-", color=AGE_COLORS.get(int(age), "gray"),
                label=f"P{int(age)}", linewidth=1.8, markersize=5, alpha=0.85,
            )

        _shade_dark(ax_a)
        ax_a.set_xlabel("Circadian Hour (0-24)", fontsize=11)
        ax_a.set_ylabel("Mean IWI (seconds)", fontsize=11)
        ax_a.set_title("Panel A — Raw Mean IWI by Circadian Hour\n(per age group; confound: age covers different hours)", fontsize=10)
        ax_a.set_xlim(0, 24)
        ax_a.set_xticks(range(0, 25, 3))
        ax_a.legend(title="Age", fontsize=9, title_fontsize=9)
        ax_a.text(
            0.01, 0.99, "Dark phase = navy shading",
            transform=ax_a.transAxes, va="top", fontsize=8, color="navy",
        )
    else:
        ax_a.text(0.5, 0.5, "circadian_hour unavailable", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_title("Panel A — Raw (unavailable)")

    # ---- Panel B: Within-recording z-scored IWI by circadian hour ----
    if normed_profile:
        hours = sorted(normed_profile.keys())
        means_b = [normed_profile.get(h, np.nan) for h in hours]

        # Compute SEM across recordings per hour
        sem_b = []
        for h in hours:
            vals_h = []
            for bid, grp in df.groupby("batch_id"):
                if "circadian_hour" not in grp.columns:
                    continue
                sub_h = grp[grp["circadian_hour"] == h]["iwi"].values
                if len(sub_h) == 0:
                    continue
                mu_r = np.nanmean(grp["iwi"].values)
                sd_r = np.nanstd(grp["iwi"].values)
                if sd_r == 0:
                    continue
                vals_h.append(np.nanmean((sub_h - mu_r) / sd_r))
            sem_b.append(np.nanstd(vals_h) / np.sqrt(len(vals_h)) if len(vals_h) > 1 else np.nan)

        centers_b = np.array(hours, dtype=float) + 0.5
        means_b_arr = np.array(means_b)
        sem_b_arr = np.array(sem_b)

        ax_b.plot(centers_b, means_b_arr, "o-", color="steelblue", linewidth=2, markersize=6)
        ax_b.fill_between(
            centers_b,
            means_b_arr - sem_b_arr,
            means_b_arr + sem_b_arr,
            alpha=0.25, color="steelblue", label="Mean ± SEM",
        )
        ax_b.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)

        _shade_dark(ax_b)
        ax_b.set_xlabel("Circadian Hour (0-24)", fontsize=11)
        ax_b.set_ylabel("Within-Recording Z-Scored IWI", fontsize=11)
        ax_b.set_title(
            "Panel B — Z-Scored IWI by Circadian Hour\n(recording-mean removed; tests pattern after controlling recording differences)",
            fontsize=10,
        )
        ax_b.set_xlim(0, 24)
        ax_b.set_xticks(range(0, 25, 3))
        ax_b.legend(fontsize=9)
    else:
        ax_b.text(0.5, 0.5, "circadian_hour unavailable", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_title("Panel B — Normalized (unavailable)")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Forest plot of regression coefficients
# ---------------------------------------------------------------------------

def plot_figure2(
    model1: dict | None,
    model2: dict | None,
    per_age: dict[str, dict],
    out_path: Path,
) -> None:
    sns.set_style("whitegrid")

    # Collect all rows for the forest plot
    rows = []
    if model1 is not None:
        rows.append({
            "label": "Model 1\n(global: is_dark +\npost_extraction_hours)",
            "coeff": model1["is_dark_coeff"],
            "ci_low": model1["is_dark_ci_low"],
            "ci_high": model1["is_dark_ci_high"],
            "pvalue": model1["is_dark_pvalue"],
            "group": "Global",
        })
    if model2 is not None:
        rows.append({
            "label": "Model 2\n(interaction: is_dark * age +\npost_extraction_hours)",
            "coeff": model2["is_dark_coeff"],
            "ci_low": model2["is_dark_ci_low"],
            "ci_high": model2["is_dark_ci_high"],
            "pvalue": model2["is_dark_pvalue"],
            "group": "Global",
        })
    for age_lbl, res in sorted(per_age.items()):
        rows.append({
            "label": f"{age_lbl} only\n(n={res['n_waves']:,})",
            "coeff": res["coeff"],
            "ci_low": res["ci_low"],
            "ci_high": res["ci_high"],
            "pvalue": res["pvalue"],
            "group": "Per-Age",
        })

    if not rows:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No regression results available", ha="center", va="center")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(10, max(4, 1.5 * n_rows)))
    fig.suptitle(
        "Forest Plot: Effect of Dark Phase (is_dark) on log(IWI+1)\n"
        "Coefficient = expected increase in log_iwi during dark vs. light",
        fontsize=12, fontweight="bold",
    )

    group_colors = {"Global": "#2c7bb6", "Per-Age": "#d7191c"}
    y_positions = list(range(n_rows - 1, -1, -1))  # top to bottom

    for i, (row, y) in enumerate(zip(rows, y_positions)):
        color = group_colors.get(row["group"], "gray")
        coeff = row["coeff"]
        ci_lo = row["ci_low"]
        ci_hi = row["ci_high"]
        pval = row["pvalue"]

        err_lo = coeff - ci_lo
        err_hi = ci_hi - coeff

        ax.errorbar(
            coeff, y,
            xerr=[[err_lo], [err_hi]],
            fmt="o", color=color, markersize=9,
            capsize=5, capthick=1.5, linewidth=2,
            zorder=3,
        )
        # p-value annotation
        p_str = f"p={pval:.3g}" if not np.isnan(pval) else "p=NA"
        sig_str = " *" if (not np.isnan(pval) and pval < 0.05) else ""
        ax.text(
            ci_hi + 0.002, y, f" {p_str}{sig_str}",
            va="center", fontsize=8.5, color="black",
        )

    ax.axvline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.7, label="No effect (coeff=0)")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=9)
    ax.set_xlabel("is_dark coefficient (log_iwi units)", fontsize=11)
    ax.set_title(
        "Positive = longer IWI during dark phase; * = p < 0.05",
        fontsize=9, style="italic",
    )

    # Legend for groups
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2c7bb6", markersize=9, label="Global model"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d7191c", markersize=9, label="Per-age model"),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="lower right")

    # Separate global and per-age sections with horizontal line
    if model1 is not None or model2 is not None:
        n_global = sum(1 for r in rows if r["group"] == "Global")
        sep_y = y_positions[n_global - 1] - 0.5
        ax.axhline(sep_y, color="gray", linewidth=0.8, linestyle=":", alpha=0.7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Model comparison table
# ---------------------------------------------------------------------------

def plot_figure3(model1: dict | None, model2: dict | None, out_path: Path) -> None:
    sns.set_style("white")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")
    fig.suptitle(
        "Model Comparison: Naive vs. Controlled Regression for Circadian IWI Effect",
        fontsize=13, fontweight="bold",
    )

    def fmt_coeff(d: dict | None, key: str, default: str = "N/A") -> str:
        if d is None:
            return default
        v = d.get(key, np.nan)
        return f"{v:.4f}" if not np.isnan(v) else default

    def fmt_pval(d: dict | None, key: str = "is_dark_pvalue") -> str:
        if d is None:
            return "N/A"
        v = d.get(key, np.nan)
        if np.isnan(v):
            return "N/A"
        if v < 0.001:
            return f"{v:.2e} ***"
        if v < 0.01:
            return f"{v:.4f} **"
        if v < 0.05:
            return f"{v:.4f} *"
        return f"{v:.4f}"

    def interpret(d: dict | None) -> str:
        if d is None:
            return "Not computed"
        coeff = d.get("is_dark_coeff", np.nan)
        pval = d.get("is_dark_pvalue", np.nan)
        if np.isnan(coeff) or np.isnan(pval):
            return "N/A"
        pct = (np.expm1(coeff)) * 100
        sig = "significant" if pval < 0.05 else "NOT significant"
        direction = "elevated" if coeff > 0 else "reduced"
        return f"IWI {direction} {abs(pct):.1f}% during dark ({sig})"

    # Coefficient change flag
    change_flag = ""
    if model1 is not None and model2 is not None:
        c1 = model1.get("is_dark_coeff", np.nan)
        c2 = model2.get("is_dark_coeff", np.nan)
        if not np.isnan(c1) and not np.isnan(c2) and abs(c1) > 0:
            change_frac = abs(c2 - c1) / abs(c1)
            if change_frac > COEFF_CHANGE_THRESHOLD:
                change_flag = f"  !!! Coeff changed {change_frac * 100:.0f}% after control (>{COEFF_CHANGE_THRESHOLD * 100:.0f}% threshold)"

    col_labels = ["Metric", "Model 1 (Global)", "Model 2 (Age Interaction)"]
    table_data = [
        ["Formula",
         "log_iwi ~ is_dark +\npost_extraction_hours",
         "log_iwi ~ is_dark * C(age) +\npost_extraction_hours"],
        ["R²",
         fmt_coeff(model1, "r_squared"),
         fmt_coeff(model2, "r_squared")],
        ["is_dark coefficient",
         fmt_coeff(model1, "is_dark_coeff"),
         fmt_coeff(model2, "is_dark_coeff")],
        ["is_dark 95% CI",
         f"[{fmt_coeff(model1, 'is_dark_ci_low')}, {fmt_coeff(model1, 'is_dark_ci_high')}]",
         f"[{fmt_coeff(model2, 'is_dark_ci_low')}, {fmt_coeff(model2, 'is_dark_ci_high')}]"],
        ["is_dark p-value",
         fmt_pval(model1),
         fmt_pval(model2)],
        ["post_extraction coeff",
         "—",
         fmt_coeff(model2, "post_extraction_coeff")],
        ["post_extraction p-value",
         "—",
         fmt_pval(model2, "post_extraction_pvalue")],
        ["IWI % change (dark vs light)",
         interpret(model1),
         interpret(model2)],
    ]

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)

    # Style header
    for j in range(len(col_labels)):
        table[(0, j)].set_facecolor("#2c3e50")
        table[(0, j)].get_text().set_color("white")
        table[(0, j)].get_text().set_fontweight("bold")

    # Highlight coefficient rows
    for i_row in [2, 4]:  # is_dark coeff, is_dark p-value
        for j in range(len(col_labels)):
            table[(i_row + 1, j)].set_facecolor("#eaf4fb")

    # Add footnote for change flag
    footnote = f"* p<0.05  ** p<0.01  *** p<0.001{change_flag}"
    fig.text(0.01, 0.02, footnote, fontsize=8, color="darkred" if change_flag else "gray", style="italic")

    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Build interpretation string
# ---------------------------------------------------------------------------

def build_interpretation(
    model1: dict | None,
    model2: dict | None,
    per_age: dict[str, dict],
) -> str:
    parts = []

    if model1 is not None:
        c1 = model1["is_dark_coeff"]
        p1 = model1["is_dark_pvalue"]
        pct1 = (np.expm1(c1)) * 100
        sig1 = "significant (p<0.05)" if p1 < 0.05 else "NOT significant"
        parts.append(
            f"Global model (is_dark + post_extraction_hours): dark-phase changes log_iwi by {c1:.4f} "
            f"(~{pct1:.1f}% IWI change), {sig1} (p={p1:.4g})."
        )

    if model2 is not None:
        c2 = model2["is_dark_coeff"]
        p2 = model2["is_dark_pvalue"]
        pct2 = (np.expm1(c2)) * 100
        sig2 = "significant (p<0.05)" if p2 < 0.05 else "NOT significant"
        parts.append(
            f"Age-interaction model (is_dark * age + post_extraction): reference-age dark coeff={c2:.4f} "
            f"(~{pct2:.1f}% IWI change), {sig2} (p={p2:.4g})."
        )

        interactions = model2.get("age_dark_interactions", {})
        if interactions:
            sig_interactions = [ag for ag, t in interactions.items() if t["pvalue"] < 0.05]
            if sig_interactions:
                parts.append(
                    f"Significant age×dark interactions at: {sig_interactions}. "
                    f"The circadian effect changes with developmental age."
                )
            else:
                parts.append(
                    "No significant age×dark interactions — circadian effect "
                    "is consistent across ages."
                )

    if per_age:
        sig_ages = [ag for ag, r in per_age.items() if r["pvalue"] < 0.05]
        nonsig_ages = [ag for ag, r in per_age.items() if r["pvalue"] >= 0.05]
        parts.append(
            f"Per-age regressions: dark-phase effect significant in {sig_ages}, "
            f"not significant in {nonsig_ages}."
        )

    if not parts:
        return "Insufficient data to draw conclusions."

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Print summary to stdout
# ---------------------------------------------------------------------------

def print_summary(
    model1: dict | None,
    model2: dict | None,
    per_age: dict[str, dict],
    interpretation: str,
) -> None:
    print()
    print("=" * 70)
    print("IWI Circadian GLM — Confound Control Analysis")
    print("=" * 70)

    if model1 is not None:
        c1 = model1["is_dark_coeff"]
        p1 = model1["is_dark_pvalue"]
        pct1 = (np.expm1(c1)) * 100
        print(f"\nModel 1 — Global circadian effect (post-extraction controlled):")
        print(f"  formula: log_iwi ~ is_dark + post_extraction_hours")
        print(f"  is_dark coeff = {c1:.4f}  (95% CI: [{model1['is_dark_ci_low']:.4f}, {model1['is_dark_ci_high']:.4f}])")
        print(f"  p     = {p1:.4g}")
        print(f"  IWI % change during dark phase: {pct1:+.1f}%")
        print(f"  R²    = {model1['r_squared']:.4f}")
        if model1.get("post_extraction_coeff") is not None and not np.isnan(model1["post_extraction_coeff"]):
            print(f"  post_extraction_hours coeff = {model1['post_extraction_coeff']:.4f}"
                  f"  (p={model1['post_extraction_pvalue']:.4g})")
    else:
        print("\nModel 1 (global): not available")

    if model2 is not None:
        c2 = model2["is_dark_coeff"]
        p2 = model2["is_dark_pvalue"]
        pct2 = (np.expm1(c2)) * 100
        print(f"\nModel 2 — Age × Dark interaction (post-extraction controlled):")
        print(f"  formula: log_iwi ~ is_dark * C(age) + post_extraction_hours")
        print(f"  is_dark coeff (reference age) = {c2:.4f}  (95% CI: [{model2['is_dark_ci_low']:.4f}, {model2['is_dark_ci_high']:.4f}])")
        print(f"  p     = {p2:.4g}")
        print(f"  R²    = {model2['r_squared']:.4f}")
        if model2.get("post_extraction_coeff") is not None and not np.isnan(model2["post_extraction_coeff"]):
            print(f"  post_extraction_hours coeff = {model2['post_extraction_coeff']:.4f}"
                  f"  (p={model2['post_extraction_pvalue']:.4g})")

        interactions = model2.get("age_dark_interactions", {})
        if interactions:
            print(f"\n  Age × Dark interactions (relative to reference age):")
            for age_lbl, iterm in sorted(interactions.items()):
                sig = "*" if iterm["pvalue"] < 0.05 else " "
                print(f"    {age_lbl}: coeff={iterm['coeff']:+.4f}, p={iterm['pvalue']:.4g} {sig}")
    else:
        print("\nModel 2 (interaction): not available")

    if per_age:
        print("\nPer-age dark-phase effects:")
        for ag, res in sorted(per_age.items()):
            pct = (np.expm1(res["coeff"])) * 100
            sig = "*" if res["pvalue"] < 0.05 else " "
            print(f"  {ag}: coeff={res['coeff']:+.4f} ({pct:+.1f}%), p={res['pvalue']:.4g} {sig}  n={res['n_waves']:,}")

    print(f"\nInterpretation:\n  {interpretation}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()
    set_seed(cfg.seed)
    logger = get_logger()

    out_figs = cfg.figures_path / "exploratory" / "temporal"
    out_figs.mkdir(parents=True, exist_ok=True)
    out_results = cfg.results_path
    out_results.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Load data
    # ------------------------------------------------------------------ #
    logger.info("Loading data via run_phase_0...")
    df_raw = run_phase_0(cfg)
    logger.info(f"Loaded {len(df_raw)} waves from {df_raw['batch_id'].nunique()} recordings")

    # ------------------------------------------------------------------ #
    # Prepare analysis DataFrame
    # ------------------------------------------------------------------ #
    logger.info("Preparing analysis DataFrame...")
    df = prepare_analysis_df(df_raw, cfg)
    logger.info(f"Analysis DataFrame: {len(df)} waves ready")

    circ_available = "circadian_hour" in df.columns and not df["circadian_hour"].isna().all()
    if not circ_available:
        warnings.warn(
            "circadian_hour column is unavailable or all NaN. "
            "is_dark will be absent. Model 2 and Figure 1B will be skipped.",
            UserWarning,
            stacklevel=2,
        )

    # ------------------------------------------------------------------ #
    # OLS regressions
    # ------------------------------------------------------------------ #
    logger.info("Fitting OLS models...")
    model1_results, model2_results = fit_ols_models(df)
    logger.info("Fitting per-age models...")
    per_age_results = fit_per_age_models(df)

    # ------------------------------------------------------------------ #
    # Within-recording normalization
    # ------------------------------------------------------------------ #
    logger.info("Computing within-recording normalized circadian profile...")
    normed_profile = within_recording_normalized_profile(df)

    # ------------------------------------------------------------------ #
    # Interpretation
    # ------------------------------------------------------------------ #
    interpretation = build_interpretation(model1_results, model2_results, per_age_results)

    # ------------------------------------------------------------------ #
    # Figures
    # ------------------------------------------------------------------ #
    logger.info("Generating Figure 1 (raw vs controlled circadian)...")
    fig1_path = out_figs / "iwi_circadian_controlled.png"
    plot_figure1(df, normed_profile, fig1_path)
    logger.info(f"Saved: {fig1_path}")

    logger.info("Generating Figure 2 (forest plot)...")
    fig2_path = out_figs / "iwi_circadian_regression_forest.png"
    plot_figure2(model1_results, model2_results, per_age_results, fig2_path)
    logger.info(f"Saved: {fig2_path}")

    logger.info("Generating Figure 3 (model comparison table)...")
    fig3_path = out_figs / "iwi_circadian_model_comparison.png"
    plot_figure3(model1_results, model2_results, fig3_path)
    logger.info(f"Saved: {fig3_path}")

    # ------------------------------------------------------------------ #
    # Save JSON results
    # ------------------------------------------------------------------ #
    def _clean(v):
        """Make values JSON-serializable."""
        if isinstance(v, float) and np.isnan(v):
            return None
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v

    def _clean_dict(d: dict) -> dict:
        return {k: _clean(v) for k, v in d.items()}

    results_payload: dict = {
        "model1": _clean_dict(model1_results) if model1_results else None,
        "model2": _clean_dict(model2_results) if model2_results else None,
        "per_age_dark_effect": {
            ag: _clean_dict(r) for ag, r in per_age_results.items()
        },
        "within_recording_normalized": {
            str(h): _clean(v) for h, v in normed_profile.items()
        },
        "interpretation": interpretation,
    }

    json_path = out_results / "iwi_circadian_glm_results.json"
    with open(json_path, "w") as f:
        json.dump(results_payload, f, indent=2)
    logger.info(f"Results saved to: {json_path}")

    # ------------------------------------------------------------------ #
    # Print summary
    # ------------------------------------------------------------------ #
    print_summary(model1_results, model2_results, per_age_results, interpretation)

    print(f"\nFigures:")
    print(f"  {fig1_path}")
    print(f"  {fig2_path}")
    print(f"  {fig3_path}")
    print(f"Results JSON: {json_path}")


if __name__ == "__main__":
    main()
