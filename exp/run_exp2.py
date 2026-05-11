"""
Experiment 2: Market Regime Labeling via Volatility-Based Partition Algorithm (Algorithm 2).

Produces VB-4 and VB-6 regime labels for S&P 500 from January 2010 to July 2024.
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

from data.download import download_monthly_sp500, download_daily_sp500, compute_monthly_volatility
from src.regime_labels import run_vb_algorithm

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_2() -> dict:
    """
    Run Experiment 2: Volatility-Based Partition Algorithm.

    Returns
    -------
    dict
        Results including VB label arrays and validation metrics.
    """
    np.random.seed(42)
    print("=" * 60)
    print("Experiment 2: Volatility-Based Partition Algorithm (VB)")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # STEP 1: Daily Data Acquisition
    # -----------------------------------------------------------------------
    print("\nSTEP 1: Downloading daily S&P 500 data...")
    daily_df = download_daily_sp500(start="2009-12-30", end="2024-08-01")
    print(f"  Daily data: {len(daily_df)} rows, {daily_df.index[0]} to {daily_df.index[-1]}")

    # -----------------------------------------------------------------------
    # STEP 2: Monthly Volatility
    # -----------------------------------------------------------------------
    print("\nSTEP 2: Computing monthly volatility sigma_t...")
    sigma_df = compute_monthly_volatility(daily_df, window=21)

    # Filter to Jan 2010 – Jul 2024
    sigma_df = sigma_df.loc["2010-01-01":"2024-07-31"]
    print(f"  Monthly sigma: {len(sigma_df)} months")

    # -----------------------------------------------------------------------
    # STEP 3: Monthly Returns
    # -----------------------------------------------------------------------
    print("\nSTEP 3: Loading monthly returns for Jan 2010 – Jul 2024...")
    monthly_df = download_monthly_sp500()
    monthly_2010 = monthly_df.loc["2010-01-01":"2024-07-31"]

    # Align sigma and returns by year-month (sigma uses month-end, monthly uses month-start)
    sigma_ym = sigma_df.index.to_period("M")
    monthly_ym = monthly_2010.index.to_period("M")
    common_ym = sigma_ym.intersection(monthly_ym)

    sigma_aligned_list, R_aligned_list, dates_aligned_list = [], [], []
    for ym in common_ym:
        sig_mask = sigma_ym == ym
        mon_mask = monthly_ym == ym
        if sig_mask.any() and mon_mask.any():
            sigma_aligned_list.append(sigma_df.loc[sig_mask, "sigma_t"].values[0])
            R_aligned_list.append(monthly_2010.loc[mon_mask, "R_t"].values[0])
            dates_aligned_list.append(monthly_2010.index[mon_mask][0])

    sigma_aligned = np.array(sigma_aligned_list)
    R_aligned = np.array(R_aligned_list)
    dates_aligned = pd.DatetimeIndex(dates_aligned_list)

    M = len(dates_aligned)
    print(f"  Aligned monthly data: M={M} months")

    # -----------------------------------------------------------------------
    # STEP 4: High/Low Volatility Classification
    # -----------------------------------------------------------------------
    z_80 = np.percentile(sigma_aligned, 80)
    high_vol = (sigma_aligned >= z_80).astype(int)
    print(f"\nSTEP 4: 80th percentile threshold z_80 = {z_80:.6f}")
    print(f"  High-vol months: {high_vol.sum()} ({high_vol.mean()*100:.1f}%)")

    # Save sigma monthly with high_vol flag
    sigma_out = pd.DataFrame(
        {"sigma_t": sigma_aligned, "high_vol_flag": high_vol},
        index=dates_aligned,
    )
    sigma_out.index.name = "date"
    sigma_out.to_csv(DATA_DIR / "sigma_monthly.csv")
    print(f"  Saved: data/sigma_monthly.csv")

    # -----------------------------------------------------------------------
    # STEPS 5-8: Run VB Algorithm for S=4 and S=6
    # -----------------------------------------------------------------------
    results = {}
    for S in [4, 6]:
        print(f"\nSTEPS 5-8: Running VB Algorithm with S={S}...")
        labels = run_vb_algorithm(R_aligned, sigma_aligned, S, percentile=80.0, random_state=42)

        assert len(labels) == M, f"Label length {len(labels)} != M={M}"
        assert np.all(labels >= 0), "Found negative labels"
        assert np.all(labels < S), f"Found labels >= S={S}"

        dist = dict(Counter(labels.tolist()))
        print(f"  S={S} label distribution: {dist}")
        for regime, count in dist.items():
            pct = count / M * 100
            print(f"    Regime {regime}: {count} months ({pct:.1f}%)")

        results[f"VB{S}_labels"] = labels
        results[f"VB{S}_dist"] = dist

        # Save to CSV
        label_df = pd.DataFrame(
            {"date": dates_aligned, "label": labels}
        ).set_index("date")
        label_df.to_csv(DATA_DIR / f"regime_labels_VB{S}.csv")
        print(f"  Saved: data/regime_labels_VB{S}.csv")

    # -----------------------------------------------------------------------
    # STEP 9: Validation Plots
    # -----------------------------------------------------------------------
    print("\nSTEP 9: Generating validation plots...")
    # Get close prices aligned to dates_aligned
    close_aligned = np.array([
        monthly_2010.loc[monthly_2010.index.to_period("M") == d.to_period("M"), "close"].values[0]
        for d in dates_aligned
    ])
    _plot_vb_regimes(
        dates_aligned,
        close_aligned,
        sigma_aligned,
        high_vol,
        z_80,
        results["VB4_labels"],
        results["VB6_labels"],
    )

    # -----------------------------------------------------------------------
    # Compare VB-4 vs RB-4 (if RB labels exist)
    # -----------------------------------------------------------------------
    rb4_path = DATA_DIR / "regime_labels_RB4.csv"
    if rb4_path.exists():
        rb4_df = pd.read_csv(rb4_path, index_col=0, parse_dates=True)
        rb4_ym = rb4_df.index.to_period("M")
        rb4_aligned = []
        for d in dates_aligned:
            mask = rb4_ym == d.to_period("M")
            if mask.any():
                rb4_aligned.append(rb4_df.loc[mask, "label"].values[0])
        if len(rb4_aligned) == M:
            rb4_2010 = np.array(rb4_aligned)
            overlap = np.mean(results["VB4_labels"] == rb4_2010)
            print(f"\n  VB-4 vs RB-4 label overlap: {overlap:.2%} (should differ meaningfully)")
            results["vb4_rb4_overlap"] = overlap

    print("\n" + "=" * 60)
    print("Experiment 2 Complete")
    print(f"  VB-4 labels: {len(results['VB4_labels'])} months, values {set(results['VB4_labels'].tolist())}")
    print(f"  VB-6 labels: {len(results['VB6_labels'])} months, values {set(results['VB6_labels'].tolist())}")
    print("=" * 60)

    return {
        "dates": dates_aligned,
        "VB4_labels": results["VB4_labels"],
        "VB6_labels": results["VB6_labels"],
        "VB4_dist": results["VB4_dist"],
        "VB6_dist": results["VB6_dist"],
        "sigma_monthly": sigma_aligned,
        "high_vol": high_vol,
        "z_80": z_80,
        "M": M,
    }


def _plot_vb_regimes(
    dates: pd.DatetimeIndex,
    close: np.ndarray,
    sigma: np.ndarray,
    high_vol: np.ndarray,
    z_80: float,
    vb4_labels: np.ndarray,
    vb6_labels: np.ndarray,
) -> None:
    """Plot volatility and regime bands for VB algorithm."""
    COLORS_4 = ["#d73027", "#fc8d59", "#91bfdb", "#4575b4"]
    COLORS_6 = ["#d73027", "#f46d43", "#fdae61", "#74add1", "#4575b4", "#313695"]

    fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=True)

    # Panel 1: Volatility with threshold
    axes[0].plot(dates, sigma, color="purple", linewidth=1.0, label="σ_t (monthly)")
    axes[0].axhline(z_80, color="red", linestyle="--", linewidth=1.5, label=f"80th pct = {z_80:.4f}")
    axes[0].fill_between(dates, sigma, z_80, where=(sigma >= z_80),
                          alpha=0.3, color="red", label="High volatility")
    axes[0].set_title("Monthly Volatility σ_t with 80th Percentile Threshold")
    axes[0].set_ylabel("Volatility")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Panel 2: VB-4 regime bands on price
    ax = axes[1]
    ax.plot(dates, close, color="black", linewidth=1.5, label="S&P 500 Close", zorder=3)
    for i in range(len(dates) - 1):
        ax.axvspan(dates[i], dates[i + 1], alpha=0.3,
                   color=COLORS_4[vb4_labels[i]], zorder=1)
    patches = [mpatches.Patch(color=COLORS_4[j], alpha=0.5, label=f"Regime {j}") for j in range(4)]
    ax.legend(handles=patches + [plt.Line2D([0], [0], color="black", linewidth=1.5, label="S&P 500")],
              loc="upper left", fontsize=8)
    ax.set_title("VB-4 Regime Labels on S&P 500")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)

    # Panel 3: VB-6 regime bands on price
    ax = axes[2]
    ax.plot(dates, close, color="black", linewidth=1.5, label="S&P 500 Close", zorder=3)
    for i in range(len(dates) - 1):
        ax.axvspan(dates[i], dates[i + 1], alpha=0.3,
                   color=COLORS_6[vb6_labels[i]], zorder=1)
    patches = [mpatches.Patch(color=COLORS_6[j], alpha=0.5, label=f"Regime {j}") for j in range(6)]
    ax.legend(handles=patches + [plt.Line2D([0], [0], color="black", linewidth=1.5, label="S&P 500")],
              loc="upper left", fontsize=8)
    ax.set_title("VB-6 Regime Labels on S&P 500")
    ax.set_ylabel("Price")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)

    plt.suptitle("S&P 500 Market Regimes — Volatility-Based Partition Algorithm", fontsize=14)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_vb_regimes.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp2_vb_regimes.png")


if __name__ == "__main__":
    results = run_experiment_2()
