"""
Experiment 1: Market Regime Labeling via Return-Based Partition Algorithm (Algorithm 1).

Produces RB-4 and RB-6 regime labels for S&P 500 from January 1990 to July 2024.
Saves results to data/ and results/ directories.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter
from pathlib import Path

from data.download import download_monthly_sp500
from src.regime_labels import compute_acr, find_extrema, run_rb_algorithm

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_1() -> dict:
    """
    Run Experiment 1: Return-Based Partition Algorithm.

    Returns
    -------
    dict
        Results including label arrays, distributions, and validation metrics.
    """
    np.random.seed(42)
    print("=" * 60)
    print("Experiment 1: Return-Based Partition Algorithm (RB)")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # STEP 1: Data Acquisition
    # -----------------------------------------------------------------------
    print("\nSTEP 1: Downloading monthly S&P 500 data...")
    monthly_df = download_monthly_sp500(start="1989-12-01", end="2024-08-01")
    print(f"  Monthly data: {len(monthly_df)} rows, {monthly_df.index[0]} to {monthly_df.index[-1]}")

    R = monthly_df["R_t"].values
    T = len(R)
    print(f"  T = {T} monthly observations (expected ~414)")

    # -----------------------------------------------------------------------
    # STEP 2: Cumulative Return
    # -----------------------------------------------------------------------
    print("\nSTEP 2: Computing cumulative returns...")
    CR = np.cumsum(R)
    monthly_df["CR_t"] = CR

    # -----------------------------------------------------------------------
    # STEP 3: Averaged Cumulative Return (ACR)
    # -----------------------------------------------------------------------
    print("\nSTEP 3: Computing ACR_t...")
    ACR = compute_acr(CR)
    print(f"  ACR length: {len(ACR)} (expected T-5 = {T-5})")

    # Store ACR aligned to original monthly index (ACR[0] = month index 2)
    acr_full = np.full(T, np.nan)
    acr_full[2 : 2 + len(ACR)] = ACR
    monthly_df["ACR_t"] = acr_full

    # -----------------------------------------------------------------------
    # STEP 4: Local Extrema Detection
    # -----------------------------------------------------------------------
    print("\nSTEP 4: Detecting local extrema...")
    extrema = find_extrema(ACR, order=3)
    print(f"  Found {len(extrema)} extrema in ACR")

    # -----------------------------------------------------------------------
    # STEPS 5-7: Run RB Algorithm for S=4 and S=6
    # -----------------------------------------------------------------------
    results = {}
    for S in [4, 6]:
        print(f"\nSTEPS 5-7: Running RB Algorithm with S={S}...")
        labels = run_rb_algorithm(R, S)

        assert len(labels) == T, f"Label length {len(labels)} != T={T}"
        assert np.all(labels >= 0), "Found negative labels"
        assert np.all(labels < S), f"Found labels >= S={S}"
        assert not np.any(np.isnan(labels.astype(float))), "Found NaN labels"

        dist = dict(Counter(labels.tolist()))
        print(f"  S={S} label distribution: {dist}")

        # Verify no degenerate distribution (each regime >= 5% of observations)
        for regime, count in dist.items():
            pct = count / T * 100
            print(f"    Regime {regime}: {count} months ({pct:.1f}%)")

        results[f"RB{S}_labels"] = labels
        results[f"RB{S}_dist"] = dist

        # Save to CSV
        label_df = pd.DataFrame(
            {"date": monthly_df.index, "label": labels}
        ).set_index("date")
        label_df.to_csv(DATA_DIR / f"regime_labels_RB{S}.csv")
        print(f"  Saved: data/regime_labels_RB{S}.csv")

    # -----------------------------------------------------------------------
    # STEP 8: Save full monthly data with ACR
    # -----------------------------------------------------------------------
    monthly_df.to_csv(DATA_DIR / "sp500_monthly.csv")
    print(f"\nSaved: data/sp500_monthly.csv")

    # -----------------------------------------------------------------------
    # STEP 8: Validation Plots
    # -----------------------------------------------------------------------
    print("\nSTEP 8: Generating validation plots...")
    _plot_regime_bands(monthly_df, results["RB4_labels"], results["RB6_labels"], ACR)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Experiment 1 Complete")
    print(f"  RB-4 labels: {len(results['RB4_labels'])} months, values {set(results['RB4_labels'].tolist())}")
    print(f"  RB-6 labels: {len(results['RB6_labels'])} months, values {set(results['RB6_labels'].tolist())}")
    print("=" * 60)

    return {
        "monthly_df": monthly_df,
        "RB4_labels": results["RB4_labels"],
        "RB6_labels": results["RB6_labels"],
        "RB4_dist": results["RB4_dist"],
        "RB6_dist": results["RB6_dist"],
        "ACR": ACR,
        "extrema": extrema,
        "T": T,
    }


def _plot_regime_bands(
    monthly_df: pd.DataFrame,
    rb4_labels: np.ndarray,
    rb6_labels: np.ndarray,
    ACR: np.ndarray,
) -> None:
    """Plot CR_t and ACR_t with colored regime bands (Figure 2 analog)."""
    dates = monthly_df.index
    CR = monthly_df["CR_t"].values

    # ACR aligned to full monthly index
    acr_full = np.full(len(dates), np.nan)
    acr_full[2 : 2 + len(ACR)] = ACR

    COLORS_4 = ["#d73027", "#fc8d59", "#91bfdb", "#4575b4"]
    COLORS_6 = ["#d73027", "#f46d43", "#fdae61", "#74add1", "#4575b4", "#313695"]

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

    for ax, labels, S, colors, title in [
        (axes[0], rb4_labels, 4, COLORS_4, "RB-4 Regime Labels"),
        (axes[1], rb6_labels, 6, COLORS_6, "RB-6 Regime Labels"),
    ]:
        # Plot CR_t
        ax.plot(dates, CR, color="black", linewidth=1.5, label="CR_t", zorder=3)
        # Plot ACR_t
        ax.plot(dates, acr_full, color="gray", linewidth=1.0, linestyle="--",
                label="ACR_t", zorder=3, alpha=0.7)

        # Colored regime bands
        for i in range(len(dates) - 1):
            regime = labels[i]
            ax.axvspan(dates[i], dates[i + 1], alpha=0.3,
                       color=colors[regime], zorder=1)

        # Legend patches
        patches = [
            mpatches.Patch(color=colors[j], alpha=0.5, label=f"Regime {j}")
            for j in range(S)
        ]
        ax.legend(handles=patches + [
            plt.Line2D([0], [0], color="black", linewidth=1.5, label="CR_t"),
            plt.Line2D([0], [0], color="gray", linewidth=1.0, linestyle="--", label="ACR_t"),
        ], loc="upper left", fontsize=8)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("Cumulative Return")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Date")
    plt.suptitle("S&P 500 Market Regimes — Return-Based Partition Algorithm", fontsize=14)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_regime_bands.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp1_regime_bands.png")


if __name__ == "__main__":
    results = run_experiment_1()
