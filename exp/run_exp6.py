"""
Experiment 6: Scaler Model Training and Combined TS+NLP Evaluation.

Trains the Scaler model to combine TS and NLP predictions.
Produces complete Table 3 results and improvement ratios.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

from src.scaler_model import ScalerModel, train_scaler_model, evaluate_combined_model, compute_improvement_ratios

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_6() -> dict:
    """
    Run Experiment 6: Scaler Model and Combined TS+NLP Evaluation.

    Returns
    -------
    dict
        Complete Table 3 results and improvement ratios.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    print("=" * 60)
    print("Experiment 6: Scaler Model + Combined TS+NLP Evaluation")
    print("=" * 60)

    # Paper targets for comparison
    paper_targets = {
        "RB4": {"ts_acc": 0.55, "ts_wF1": 0.39, "combined_acc": 0.81, "combined_wF1": 0.82},
        "RB6": {"ts_acc": 0.55, "ts_wF1": 0.39, "combined_acc": 0.72, "combined_wF1": 0.68},
        "VB4": {"ts_acc": 0.64, "ts_wF1": 0.49, "combined_acc": 0.82, "combined_wF1": 0.78},
        "VB6": {"ts_acc": 0.37, "ts_wF1": 0.36, "combined_acc": 0.64, "combined_wF1": 0.66},
    }

    all_results = {}

    for label_type, S in [("RB4", 4), ("RB6", 6), ("VB4", 4), ("VB6", 6)]:
        print(f"\n{'='*40}")
        print(f"Scaler Model: {label_type} (S={S})")
        print(f"{'='*40}")

        # -----------------------------------------------------------------------
        # STEP 1: Load Pre-Computed Predictions
        # -----------------------------------------------------------------------
        required_files = [
            DATA_DIR / f"P1t_train_{label_type}.npy",
            DATA_DIR / f"P1t_test_{label_type}.npy",
            DATA_DIR / f"P2t_train_{label_type}.npy",
            DATA_DIR / f"P2t_test_{label_type}.npy",
            DATA_DIR / f"y_train_{label_type}.npy",
            DATA_DIR / f"y_test_{label_type}.npy",
        ]

        missing = [f for f in required_files if not f.exists()]
        if missing:
            print(f"  Missing files: {[f.name for f in missing]}")
            print(f"  Skipping {label_type}")
            continue

        P1_train = np.load(DATA_DIR / f"P1t_train_{label_type}.npy")
        P1_test = np.load(DATA_DIR / f"P1t_test_{label_type}.npy")
        P2_train = np.load(DATA_DIR / f"P2t_train_{label_type}.npy")
        P2_test = np.load(DATA_DIR / f"P2t_test_{label_type}.npy")
        y_train = np.load(DATA_DIR / f"y_train_{label_type}.npy")
        y_test = np.load(DATA_DIR / f"y_test_{label_type}.npy")

        print(f"  Train: {len(y_train)} samples, Test: {len(y_test)} samples")
        print(f"  P1 shape: {P1_train.shape}, P2 shape: {P2_train.shape}")

        # Validate shapes
        assert P1_train.shape[1] == S, f"P1 dim {P1_train.shape[1]} != S={S}"
        assert P2_train.shape[1] == S, f"P2 dim {P2_train.shape[1]} != S={S}"

        # -----------------------------------------------------------------------
        # TS-only baseline (from exp4)
        # -----------------------------------------------------------------------
        pred_ts_test = np.argmax(P1_test, axis=1)
        ts_acc = accuracy_score(y_test, pred_ts_test)
        ts_wF1 = f1_score(y_test, pred_ts_test, average="weighted", zero_division=0)
        print(f"  TS-only — Acc: {ts_acc:.2%}, wF1: {ts_wF1:.4f}")

        # -----------------------------------------------------------------------
        # STEP 2-4: Train Scaler Model
        # -----------------------------------------------------------------------
        scaler_result = train_scaler_model(
            P1_train=P1_train,
            P2_train=P2_train,
            y_train=y_train,
            S=S,
            random_state=42,
            epochs=100,
            batch_size=16,
            lr=5e-3,
            weight_decay=1e-2,
        )

        scaler_model = scaler_result["model"]

        # -----------------------------------------------------------------------
        # STEP 5: Evaluate Combined Model
        # -----------------------------------------------------------------------
        eval_result = evaluate_combined_model(
            P1_test=P1_test,
            P2_test=P2_test,
            y_test=y_test,
            scaler_model=scaler_model,
        )

        combined_acc = eval_result["acc"]
        combined_wF1 = eval_result["wF1"]

        # -----------------------------------------------------------------------
        # Improvement Ratios
        # -----------------------------------------------------------------------
        improvements = compute_improvement_ratios(ts_acc, ts_wF1, combined_acc, combined_wF1)
        print(f"  Accuracy uplift: {improvements['acc_uplift_pct']:+.1f}%")
        print(f"  wF1 uplift:      {improvements['wF1_uplift_pct']:+.1f}%")

        # -----------------------------------------------------------------------
        # Save Results
        # -----------------------------------------------------------------------
        torch.save(scaler_model.state_dict(), DATA_DIR / f"scaler_model_{label_type}.pt")
        np.save(DATA_DIR / f"P_combined_test_{label_type}.npy", eval_result["P_combined"])
        np.save(DATA_DIR / f"scaler_weights_{label_type}.npy", eval_result["weights"])

        all_results[label_type] = {
            "ts_acc": ts_acc,
            "ts_wF1": ts_wF1,
            "combined_acc": combined_acc,
            "combined_wF1": combined_wF1,
            "acc_uplift_pct": improvements["acc_uplift_pct"],
            "wF1_uplift_pct": improvements["wF1_uplift_pct"],
            "mean_w1": eval_result["weights"][:, 0].mean(),
            "mean_w2": eval_result["weights"][:, 1].mean(),
            "scaler_model": scaler_model,
            "train_losses": scaler_result["train_losses"],
        }

    # -----------------------------------------------------------------------
    # STEP 7: Construct Full Table 3
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("TABLE 3: TS vs TS+NLP Results")
    print("=" * 70)
    print(f"{'Config':<8} {'TS Acc':>8} {'TS wF1':>8} {'NLP Acc':>9} {'NLP wF1':>9} {'Acc↑%':>7} {'wF1↑%':>7}")
    print("-" * 70)

    table_rows = []
    for label_type in ["RB4", "RB6", "VB4", "VB6"]:
        if label_type not in all_results:
            continue
        r = all_results[label_type]
        print(
            f"{label_type:<8} {r['ts_acc']:>8.2%} {r['ts_wF1']:>8.4f} "
            f"{r['combined_acc']:>9.2%} {r['combined_wF1']:>9.4f} "
            f"{r['acc_uplift_pct']:>+7.1f} {r['wF1_uplift_pct']:>+7.1f}"
        )
        table_rows.append({
            "Config": label_type,
            "TS_Acc": r["ts_acc"],
            "TS_wF1": r["ts_wF1"],
            "Combined_Acc": r["combined_acc"],
            "Combined_wF1": r["combined_wF1"],
            "Acc_Uplift_Pct": r["acc_uplift_pct"],
            "wF1_Uplift_Pct": r["wF1_uplift_pct"],
            "Mean_w1_TS": r["mean_w1"],
            "Mean_w2_NLP": r["mean_w2"],
        })

    # Save results table
    results_df = pd.DataFrame(table_rows)
    results_df.to_csv(RESULTS_DIR / "results_table3.csv", index=False)
    print(f"\nSaved: results/results_table3.csv")

    # -----------------------------------------------------------------------
    # STEP 8: Hypothesis Validation
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("HYPOTHESIS VALIDATION")
    print("=" * 60)

    hypotheses_passed = 0
    hypotheses_total = 0

    for label_type in ["RB4", "RB6", "VB4", "VB6"]:
        if label_type not in all_results:
            continue
        r = all_results[label_type]

        # H1: TS+NLP accuracy > TS accuracy
        h1 = r["combined_acc"] > r["ts_acc"]
        hypotheses_total += 1
        if h1:
            hypotheses_passed += 1
        print(f"  {label_type} H1 (combined_acc > ts_acc): {'PASS' if h1 else 'FAIL'} "
              f"({r['combined_acc']:.2%} vs {r['ts_acc']:.2%})")

        # H2: TS+NLP wF1 > TS wF1
        h2 = r["combined_wF1"] > r["ts_wF1"]
        hypotheses_total += 1
        if h2:
            hypotheses_passed += 1
        print(f"  {label_type} H2 (combined_wF1 > ts_wF1): {'PASS' if h2 else 'FAIL'} "
              f"({r['combined_wF1']:.4f} vs {r['ts_wF1']:.4f})")

    print(f"\n  Hypotheses passed: {hypotheses_passed}/{hypotheses_total}")

    # Save improvement ratios
    improvement_data = {
        k: {
            "acc_uplift_pct": v["acc_uplift_pct"],
            "wF1_uplift_pct": v["wF1_uplift_pct"],
        }
        for k, v in all_results.items()
    }
    with open(RESULTS_DIR / "improvement_ratios.json", "w") as f:
        json.dump(improvement_data, f, indent=2)
    print(f"  Saved: results/improvement_ratios.json")

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_table3_comparison(all_results, paper_targets)
    _plot_scaler_weights(all_results)
    _plot_training_losses(all_results)

    print("\n" + "=" * 60)
    print("Experiment 6 Complete")
    print("=" * 60)

    return {
        "results": all_results,
        "table": results_df,
        "hypotheses_passed": hypotheses_passed,
        "hypotheses_total": hypotheses_total,
    }


def _plot_table3_comparison(all_results: dict, paper_targets: dict) -> None:
    """Plot Table 3 comparison: TS vs TS+NLP vs Paper targets."""
    configs = [k for k in ["RB4", "RB6", "VB4", "VB6"] if k in all_results]
    if not configs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(configs))
    width = 0.25

    # Accuracy
    ax = axes[0]
    ts_accs = [all_results[k]["ts_acc"] for k in configs]
    combined_accs = [all_results[k]["combined_acc"] for k in configs]
    paper_accs = [paper_targets[k]["combined_acc"] for k in configs]

    ax.bar(x - width, ts_accs, width, label="TS Only", color="steelblue", alpha=0.8)
    ax.bar(x, combined_accs, width, label="TS+NLP", color="forestgreen", alpha=0.8)
    ax.bar(x + width, paper_accs, width, label="Paper Target", color="orange", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy: TS vs TS+NLP vs Paper")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis="y")
    for i, (ts, comb) in enumerate(zip(ts_accs, combined_accs)):
        ax.text(x[i] - width, ts + 0.01, f"{ts:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i], comb + 0.01, f"{comb:.2f}", ha="center", va="bottom", fontsize=8)

    # wF1
    ax = axes[1]
    ts_wf1s = [all_results[k]["ts_wF1"] for k in configs]
    combined_wf1s = [all_results[k]["combined_wF1"] for k in configs]
    paper_wf1s = [paper_targets[k]["combined_wF1"] for k in configs]

    ax.bar(x - width, ts_wf1s, width, label="TS Only", color="steelblue", alpha=0.8)
    ax.bar(x, combined_wf1s, width, label="TS+NLP", color="forestgreen", alpha=0.8)
    ax.bar(x + width, paper_wf1s, width, label="Paper Target", color="orange", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Weighted F1")
    ax.set_title("wF1: TS vs TS+NLP vs Paper")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Table 3: TS vs TS+NLP Model Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp6_table3_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp6_table3_comparison.png")


def _plot_scaler_weights(all_results: dict) -> None:
    """Plot mean scaler weights (w1 vs w2) for each configuration."""
    configs = [k for k in ["RB4", "RB6", "VB4", "VB6"] if k in all_results]
    if not configs:
        return

    w1s = [all_results[k]["mean_w1"] for k in configs]
    w2s = [all_results[k]["mean_w2"] for k in configs]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(configs))
    width = 0.35

    ax.bar(x - width/2, w1s, width, label="w1 (TS)", color="steelblue", alpha=0.8)
    ax.bar(x + width/2, w2s, width, label="w2 (NLP)", color="coral", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.set_ylabel("Mean Weight")
    ax.set_title("Scaler Model: Mean Adaptive Weights (w1 vs w2)")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax.grid(True, alpha=0.3, axis="y")

    for i, (w1, w2) in enumerate(zip(w1s, w2s)):
        ax.text(x[i] - width/2, w1 + 0.01, f"{w1:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(x[i] + width/2, w2 + 0.01, f"{w2:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp6_scaler_weights.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp6_scaler_weights.png")


def _plot_training_losses(all_results: dict) -> None:
    """Plot scaler training losses."""
    configs = [k for k in ["RB4", "RB6", "VB4", "VB6"] if k in all_results]
    if not configs:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for label_type in configs:
        losses = all_results[label_type]["train_losses"]
        ax.plot(losses, label=label_type, linewidth=1.5)

    ax.set_title("Scaler Model Training Losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp6_scaler_training_losses.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp6_scaler_training_losses.png")


if __name__ == "__main__":
    results = run_experiment_6()
