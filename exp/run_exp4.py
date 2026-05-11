"""
Experiment 4: Time-Series (TS) Baseline Model Training and Evaluation.

Trains LSTM + 4-layer GeLU network for each of 4 label configurations
(RB-4, RB-6, VB-4, VB-6) and evaluates on test set.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle
from pathlib import Path

from data.download import download_monthly_sp500, download_daily_sp500, compute_monthly_volatility
from src.ts_model import build_ts_features, train_ts_model

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_4() -> dict:
    """
    Run Experiment 4: TS Baseline Model.

    Returns
    -------
    dict
        Results for all 4 label configurations.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    print("=" * 60)
    print("Experiment 4: Time-Series (TS) Baseline Model")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # STEP 1: Load Data
    # -----------------------------------------------------------------------
    print("\nSTEP 1: Loading data...")
    monthly_df = download_monthly_sp500()
    daily_df = download_daily_sp500()
    sigma_df = compute_monthly_volatility(daily_df)

    # Load regime labels
    label_configs = {}
    for label_type in ["RB4", "RB6", "VB4", "VB6"]:
        label_path = DATA_DIR / f"regime_labels_{label_type}.csv"
        if label_path.exists():
            ldf = pd.read_csv(label_path, index_col=0, parse_dates=True)
            label_configs[label_type] = ldf["label"].values.astype(np.int32)
            print(f"  Loaded {label_type}: {len(label_configs[label_type])} labels")
        else:
            print(f"  WARNING: {label_path} not found. Run exp1/exp2 first.")

    # -----------------------------------------------------------------------
    # STEP 2: Feature Engineering
    # -----------------------------------------------------------------------
    print("\nSTEP 2: Building feature matrix X_t...")
    X_full, dates_full = build_ts_features(monthly_df, sigma_df)
    print(f"  Feature matrix: {X_full.shape} (N={X_full.shape[0]}, features={X_full.shape[1]})")

    # -----------------------------------------------------------------------
    # STEPS 3-10: Train and Evaluate for Each Configuration
    # -----------------------------------------------------------------------
    all_results = {}
    split_indices_saved = False

    for label_type, S in [("RB4", 4), ("RB6", 6), ("VB4", 4), ("VB6", 6)]:
        if label_type not in label_configs:
            print(f"\nSkipping {label_type} (labels not found)")
            continue

        print(f"\n{'='*40}")
        print(f"Training TS Model: {label_type} (S={S})")
        print(f"{'='*40}")

        # Align labels with feature dates
        if label_type.startswith("RB"):
            # RB labels: Jan 1990 to Jul 2024 (414 months)
            rb_label_path = DATA_DIR / f"regime_labels_{label_type}.csv"
            rb_df = pd.read_csv(rb_label_path, index_col=0, parse_dates=True)
            # Align with feature dates
            common_dates = dates_full.intersection(rb_df.index)
            X_aligned = X_full[np.isin(dates_full, common_dates)]
            y_aligned = rb_df.loc[common_dates, "label"].values.astype(np.int32)
            dates_aligned = common_dates
        else:
            # VB labels: Jan 2010 to Jul 2024
            vb_label_path = DATA_DIR / f"regime_labels_{label_type}.csv"
            vb_df = pd.read_csv(vb_label_path, index_col=0, parse_dates=True)
            common_dates = dates_full.intersection(vb_df.index)
            X_aligned = X_full[np.isin(dates_full, common_dates)]
            y_aligned = vb_df.loc[common_dates, "label"].values.astype(np.int32)
            dates_aligned = common_dates

        # Shift labels: predict next month's regime
        # y_t = label[t+1], so drop last row
        X_for_pred = X_aligned[:-1]
        y_for_pred = y_aligned[1:]
        dates_for_pred = dates_aligned[:-1]

        print(f"  Aligned data: {len(X_for_pred)} samples")

        # Train model
        result = train_ts_model(
            X=X_for_pred,
            y=y_for_pred,
            dates=dates_for_pred,
            S=S,
            eval_start="2019-01-01",
            eval_end="2024-02-01",
            test_size=0.2,
            random_state=42,
            epochs=50,
            batch_size=16,
            lr=5e-3,
            weight_decay=1e-2,
            hidden_dim=256,
        )

        all_results[label_type] = result

        # Save model and predictions
        torch.save(result["model"].state_dict(), DATA_DIR / f"ts_model_{label_type}.pt")
        np.save(DATA_DIR / f"P1t_test_{label_type}.npy", result["P1t_test"])
        np.save(DATA_DIR / f"P1t_train_{label_type}.npy", result["P1t_train"])
        np.save(DATA_DIR / f"y_test_{label_type}.npy", result["y_test"])
        np.save(DATA_DIR / f"y_train_{label_type}.npy", result["y_train"])

        # Save split indices (once, using RB4 as reference)
        if not split_indices_saved and label_type == "RB4":
            np.save(DATA_DIR / "train_idx.npy", result["train_idx"])
            np.save(DATA_DIR / "test_idx.npy", result["test_idx"])
            split_indices_saved = True

        with open(DATA_DIR / f"feature_scaler_{label_type}.pkl", "wb") as f:
            pickle.dump(result["scaler"], f)

        print(f"  Saved model and predictions for {label_type}")

    # -----------------------------------------------------------------------
    # Results Summary Table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Experiment 4 Results Summary (TS Baseline)")
    print("=" * 60)
    print(f"{'Config':<8} {'Accuracy':>10} {'wF1':>8} {'Last-State':>12}")
    print("-" * 42)

    summary = {}
    for label_type in ["RB4", "RB6", "VB4", "VB6"]:
        if label_type in all_results:
            r = all_results[label_type]
            print(f"{label_type:<8} {r['acc']:>10.2%} {r['wF1']:>8.4f} {r['last_state_acc']:>12.2%}")
            summary[label_type] = {"acc": r["acc"], "wF1": r["wF1"], "last_state_acc": r["last_state_acc"]}

    # -----------------------------------------------------------------------
    # Training Loss Plots
    # -----------------------------------------------------------------------
    _plot_training_summary(all_results)

    print("\n" + "=" * 60)
    print("Experiment 4 Complete")
    print("=" * 60)

    return {"results": all_results, "summary": summary}


def _plot_training_summary(all_results: dict) -> None:
    """Plot accuracy comparison for TS model across configurations."""
    configs = [k for k in ["RB4", "RB6", "VB4", "VB6"] if k in all_results]
    if not configs:
        return

    accs = [all_results[k]["acc"] for k in configs]
    wf1s = [all_results[k]["wF1"] for k in configs]
    last_state = [all_results[k]["last_state_acc"] for k in configs]

    # Paper targets
    paper_acc = {"RB4": 0.55, "RB6": 0.55, "VB4": 0.64, "VB6": 0.37}
    paper_wf1 = {"RB4": 0.39, "RB6": 0.39, "VB4": 0.49, "VB6": 0.36}

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(configs))
    width = 0.3

    # Accuracy
    ax = axes[0]
    bars1 = ax.bar(x - width/2, accs, width, label="TS Model", color="steelblue", alpha=0.8)
    bars2 = ax.bar(x + width/2, [paper_acc.get(k, 0) for k in configs], width,
                   label="Paper Target", color="orange", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Accuracy")
    ax.set_title("TS Model Accuracy vs Paper Targets")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis="y")
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)

    # wF1
    ax = axes[1]
    bars1 = ax.bar(x - width/2, wf1s, width, label="TS Model", color="steelblue", alpha=0.8)
    bars2 = ax.bar(x + width/2, [paper_wf1.get(k, 0) for k in configs], width,
                   label="Paper Target", color="orange", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Weighted F1")
    ax.set_title("TS Model wF1 vs Paper Targets")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis="y")
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Experiment 4: TS Baseline Model Results", fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_ts_results.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp4_ts_results.png")


if __name__ == "__main__":
    results = run_experiment_4()
