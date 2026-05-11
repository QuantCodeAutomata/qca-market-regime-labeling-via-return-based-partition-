"""
Experiment 5: NLP Probability Model Training.

Trains lightweight NLP model (sentence embeddings + MLP) for regime classification
from news. Produces P_{2,t} probability vectors for the test set.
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
from pathlib import Path
from typing import Dict, List

from data.download import download_monthly_sp500
from src.nlp_model import (
    LightweightNLPModel,
    generate_synthetic_monthly_news,
    generate_monthly_nlp_predictions,
    train_nlp_model,
)
from src.scoring_model import embed_news_titles, ScoringModel

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_5() -> dict:
    """
    Run Experiment 5: NLP Probability Model.

    Returns
    -------
    dict
        Results including P_{2,t} arrays for all configurations.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    print("=" * 60)
    print("Experiment 5: NLP Probability Model")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # STEP 1: Load Monthly Data and Labels
    # -----------------------------------------------------------------------
    print("\nSTEP 1: Loading data and labels...")
    monthly_df = download_monthly_sp500()

    # Evaluation period: Jan 2019 to Jan 2024
    eval_mask = (monthly_df.index >= "2019-01-01") & (monthly_df.index < "2024-02-01")
    eval_df = monthly_df[eval_mask]
    eval_dates = eval_df.index
    eval_returns = eval_df["R_t"].values

    print(f"  Evaluation period: {eval_dates[0]} to {eval_dates[-1]} ({len(eval_dates)} months)")

    # Load train/test split indices (from exp4)
    train_idx_path = DATA_DIR / "train_idx.npy"
    test_idx_path = DATA_DIR / "test_idx.npy"

    if train_idx_path.exists():
        train_idx = np.load(train_idx_path)
        test_idx = np.load(test_idx_path)
        print(f"  Loaded split: {len(train_idx)} train, {len(test_idx)} test")
    else:
        from sklearn.model_selection import train_test_split
        all_idx = np.arange(len(eval_dates))
        train_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42, shuffle=True)
        np.save(DATA_DIR / "train_idx.npy", train_idx)
        np.save(DATA_DIR / "test_idx.npy", test_idx)
        print(f"  Created split: {len(train_idx)} train, {len(test_idx)} test")

    # -----------------------------------------------------------------------
    # STEP 2: Generate Synthetic Monthly News
    # -----------------------------------------------------------------------
    print("\nSTEP 2: Generating synthetic monthly news...")
    # Training period: Jan 2010 to Dec 2018
    train_news_mask = (monthly_df.index >= "2010-01-01") & (monthly_df.index < "2019-01-01")
    train_news_df = monthly_df[train_news_mask]

    monthly_news_train = generate_synthetic_monthly_news(
        train_news_df.index,
        train_news_df["R_t"].values,
        random_state=42,
    )

    # Evaluation period news
    monthly_news_eval = generate_synthetic_monthly_news(
        eval_dates,
        eval_returns,
        random_state=123,
    )

    print(f"  Training news months: {len(monthly_news_train)}")
    print(f"  Evaluation news months: {len(monthly_news_eval)}")

    # -----------------------------------------------------------------------
    # STEP 3: Load Scoring Model and Compute q_{t,i}
    # -----------------------------------------------------------------------
    print("\nSTEP 3: Loading scoring model and computing q scores...")
    scoring_model_path = DATA_DIR / "scoring_model.pt"

    scoring_model = ScoringModel(embed_dim=384)
    if scoring_model_path.exists():
        scoring_model.load_state_dict(torch.load(scoring_model_path, map_location="cpu"))
        print("  Loaded scoring model from disk")
    else:
        print("  WARNING: scoring_model.pt not found. Using random scoring model.")

    scoring_model.eval()

    def compute_q_scores_for_month(news_list: List[str]) -> np.ndarray:
        """Compute market-mover scores for a list of news items."""
        if not news_list:
            return np.array([])
        embeddings = embed_news_titles(news_list)
        with torch.no_grad():
            emb_t = torch.FloatTensor(embeddings)
            q = scoring_model.predict_proba(emb_t).numpy().flatten()
        return q

    # Pre-compute embeddings and q scores for all months
    print("  Computing embeddings and q scores for training months...")
    monthly_embeddings_train = {}
    monthly_q_train = {}
    for month_key, news_list in monthly_news_train.items():
        if news_list:
            embs = embed_news_titles(news_list)
            q = compute_q_scores_for_month(news_list)
            monthly_embeddings_train[month_key] = embs
            monthly_q_train[month_key] = q

    print("  Computing embeddings and q scores for evaluation months...")
    monthly_embeddings_eval = {}
    monthly_q_eval = {}
    for month_key, news_list in monthly_news_eval.items():
        if news_list:
            embs = embed_news_titles(news_list)
            q = compute_q_scores_for_month(news_list)
            monthly_embeddings_eval[month_key] = embs
            monthly_q_eval[month_key] = q

    # -----------------------------------------------------------------------
    # STEPS 4-8: Train NLP Model for Each Configuration
    # -----------------------------------------------------------------------
    all_results = {}

    for label_type, S in [("RB4", 4), ("RB6", 6), ("VB4", 4), ("VB6", 6)]:
        print(f"\n{'='*40}")
        print(f"Training NLP Model: {label_type} (S={S})")
        print(f"{'='*40}")

        # Load labels for training period
        label_path = DATA_DIR / f"regime_labels_{label_type}.csv"
        if not label_path.exists():
            print(f"  Skipping {label_type}: labels not found")
            continue

        label_df = pd.read_csv(label_path, index_col=0, parse_dates=True)

        # Build monthly_labels dict for training period (predict next month)
        train_months_list = sorted(monthly_embeddings_train.keys())
        monthly_labels_train = {}
        for month_key in train_months_list:
            try:
                month_date = pd.to_datetime(month_key + "-01")
                next_month = month_date + pd.DateOffset(months=1)
                # Find closest label date
                if next_month in label_df.index:
                    monthly_labels_train[month_key] = int(label_df.loc[next_month, "label"])
                else:
                    # Find nearest
                    diffs = abs(label_df.index - next_month)
                    nearest = label_df.index[diffs.argmin()]
                    if diffs.min() <= pd.Timedelta(days=35):
                        monthly_labels_train[month_key] = int(label_df.loc[nearest, "label"])
            except Exception:
                pass

        print(f"  Training months with labels: {len(monthly_labels_train)}")

        # Train NLP model
        nlp_result = train_nlp_model(
            monthly_news=monthly_news_train,
            monthly_labels=monthly_labels_train,
            monthly_q_scores=monthly_q_train,
            monthly_embeddings=monthly_embeddings_train,
            S=S,
            train_months=train_months_list,
            random_state=42,
            epochs=15,
            lr=5e-3,
            weight_decay=1e-2,
        )

        nlp_model = nlp_result["model"]

        # Generate P_{2,t} for evaluation period
        eval_month_keys = [d.strftime("%Y-%m") for d in eval_dates]

        P2t_eval = generate_monthly_nlp_predictions(
            monthly_embeddings=monthly_embeddings_eval,
            monthly_q_scores=monthly_q_eval,
            nlp_model=nlp_model,
            months=eval_month_keys,
            S=S,
        )

        # Split into train/test using same indices as exp4.
        # exp4 used all N_eval months in the eval period (including the last month
        # whose target is the following month's label, which exists in the full
        # label array). So P2t_eval has the same length as exp4's eval set.
        P2t_for_pred = P2t_eval  # same length as exp4 eval period

        P2t_train = P2t_for_pred[train_idx]
        P2t_test = P2t_for_pred[test_idx]

        # Save predictions
        np.save(DATA_DIR / f"P2t_test_{label_type}.npy", P2t_test)
        np.save(DATA_DIR / f"P2t_train_{label_type}.npy", P2t_train)

        # Save model
        torch.save(nlp_model.state_dict(), DATA_DIR / f"nlp_model_{label_type}.pt")

        # Compute standalone NLP accuracy (diagnostic)
        y_test = np.load(DATA_DIR / f"y_test_{label_type}.npy")
        pred_nlp = np.argmax(P2t_test, axis=1)
        from sklearn.metrics import accuracy_score, f1_score
        nlp_acc = accuracy_score(y_test, pred_nlp)
        nlp_wf1 = f1_score(y_test, pred_nlp, average="weighted", zero_division=0)

        print(f"  NLP standalone — Acc: {nlp_acc:.2%}, wF1: {nlp_wf1:.4f}")
        print(f"  Empty I_t months: {(P2t_eval == 1/S).all(axis=1).sum()} / {len(P2t_eval)}")

        all_results[label_type] = {
            "model": nlp_model,
            "P2t_test": P2t_test,
            "P2t_train": P2t_train,
            "nlp_acc": nlp_acc,
            "nlp_wf1": nlp_wf1,
            "train_losses": nlp_result["train_losses"],
        }

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    _plot_nlp_training_losses(all_results)

    print("\n" + "=" * 60)
    print("Experiment 5 Complete")
    for label_type, r in all_results.items():
        print(f"  {label_type}: NLP Acc={r['nlp_acc']:.2%}, wF1={r['nlp_wf1']:.4f}")
    print("=" * 60)

    return all_results


def _plot_nlp_training_losses(all_results: dict) -> None:
    """Plot NLP model training losses."""
    configs = [k for k in ["RB4", "RB6", "VB4", "VB6"] if k in all_results]
    if not configs:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for label_type in configs:
        losses = all_results[label_type]["train_losses"]
        ax.plot(losses, label=label_type, linewidth=1.5)

    ax.set_title("NLP Model Training Losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp5_nlp_training_losses.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp5_nlp_training_losses.png")


if __name__ == "__main__":
    results = run_experiment_5()
