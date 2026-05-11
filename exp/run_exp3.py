"""
Experiment 3: News Scoring Dataset Construction and Scoring Model Training.

Identifies significant market days, generates/loads news dataset S1,
labels news by cross-source cosine similarity, and trains binary scoring model.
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

from data.download import download_daily_sp500
from src.scoring_model import (
    find_significant_days,
    generate_synthetic_news_dataset,
    train_scoring_model,
    embed_news_titles,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment_3() -> dict:
    """
    Run Experiment 3: News Scoring Dataset and Scoring Model.

    Returns
    -------
    dict
        Results including scoring model, significant days, and evaluation metrics.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    print("=" * 60)
    print("Experiment 3: News Scoring Model")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # STEP 1-2: Identify Significant Days
    # -----------------------------------------------------------------------
    print("\nSTEPS 1-2: Identifying significant market days...")
    daily_df = download_daily_sp500()

    sig_df = find_significant_days(daily_df, lookback=21, sigma_multiplier=3.0)
    sig_days = sig_df[sig_df["is_significant"]]

    print(f"  Total trading days: {len(sig_df)}")
    print(f"  Significant days: {len(sig_days)} ({len(sig_days)/len(sig_df)*100:.1f}%)")

    # Save significant days
    sig_df.to_csv(DATA_DIR / "significant_days.csv")
    print(f"  Saved: data/significant_days.csv")

    # -----------------------------------------------------------------------
    # STEP 3: News Collection (Synthetic for reproducibility)
    # -----------------------------------------------------------------------
    print("\nSTEP 3: Generating synthetic news dataset S1 (Jan 2016 – Dec 2018)...")
    news_df = generate_synthetic_news_dataset(
        sig_df,
        train_start="2016-01-01",
        train_end="2018-12-31",
        random_state=42,
    )
    print(f"  News items in S1: {len(news_df)}")
    print(f"  Label distribution: {news_df['label'].value_counts().to_dict()}")

    # Save news dataset
    news_df.to_csv(DATA_DIR / "news_S1_labeled.csv", index=False)
    print(f"  Saved: data/news_S1_labeled.csv")

    # -----------------------------------------------------------------------
    # STEP 4-5: Embed titles and verify cosine similarity distribution
    # -----------------------------------------------------------------------
    print("\nSTEPS 4-5: Embedding news titles and checking similarity distribution...")
    sample_titles = news_df["title"].head(100).tolist()
    sample_embeddings = embed_news_titles(sample_titles)

    # Compute pairwise cosine similarities for a sample
    sim_matrix = sample_embeddings @ sample_embeddings.T
    upper_tri = sim_matrix[np.triu_indices(len(sample_titles), k=1)]
    print(f"  Sample cosine similarity stats:")
    print(f"    Mean: {upper_tri.mean():.4f}")
    print(f"    Std:  {upper_tri.std():.4f}")
    print(f"    >0.8: {(upper_tri > 0.8).mean()*100:.1f}%")

    # -----------------------------------------------------------------------
    # STEP 6-7: Train Scoring Model
    # -----------------------------------------------------------------------
    print("\nSTEPS 6-7: Training scoring model...")
    scoring_results = train_scoring_model(
        news_df,
        random_state=42,
        epochs=15,
        batch_size=16,
        lr=5e-3,
        weight_decay=1e-2,
    )

    print(f"\n  Scoring Model Results:")
    print(f"    Accuracy:  {scoring_results['accuracy']:.2%}")
    print(f"    F1:        {scoring_results['f1']:.4f}")
    print(f"    Precision: {scoring_results['precision']:.4f}")
    print(f"    Recall:    {scoring_results['recall']:.4f}")

    # Save model
    model_path = DATA_DIR / "scoring_model.pt"
    torch.save(scoring_results["model"].state_dict(), model_path)
    print(f"  Saved: data/scoring_model.pt")

    # -----------------------------------------------------------------------
    # STEP 9: Validation Plots
    # -----------------------------------------------------------------------
    print("\nSTEP 9: Generating validation plots...")
    _plot_significant_days(sig_df, daily_df)
    _plot_similarity_distribution(upper_tri)

    print("\n" + "=" * 60)
    print("Experiment 3 Complete")
    print(f"  Significant days: {len(sig_days)}")
    print(f"  News items (S1): {len(news_df)}")
    print(f"  Scoring model accuracy: {scoring_results['accuracy']:.2%}")
    print("=" * 60)

    return {
        "sig_df": sig_df,
        "news_df": news_df,
        "scoring_model": scoring_results["model"],
        "accuracy": scoring_results["accuracy"],
        "f1": scoring_results["f1"],
        "precision": scoring_results["precision"],
        "recall": scoring_results["recall"],
        "n_significant_days": len(sig_days),
        "n_news_items": len(news_df),
    }


def _plot_significant_days(sig_df: pd.DataFrame, daily_df: pd.DataFrame) -> None:
    """Plot daily returns with significant days highlighted."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)

    # Panel 1: Daily returns
    ax = axes[0]
    ax.plot(sig_df.index, sig_df["r_t"], color="steelblue", linewidth=0.5, alpha=0.7)
    sig_mask = sig_df["is_significant"]
    ax.scatter(sig_df.index[sig_mask], sig_df.loc[sig_mask, "r_t"],
               color="red", s=20, zorder=5, label=f"Significant days (n={sig_mask.sum()})")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_title("S&P 500 Daily Returns with Significant Days (3-sigma rule)")
    ax.set_ylabel("Daily Return")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 2: Rolling sigma
    ax = axes[1]
    ax.plot(sig_df.index, sig_df["sigma_t"], color="purple", linewidth=0.8, alpha=0.8)
    ax.set_title("Rolling 21-day Volatility σ_t")
    ax.set_ylabel("Volatility")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)

    plt.suptitle("Significant Market Days Detection", fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_significant_days.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp3_significant_days.png")


def _plot_similarity_distribution(similarities: np.ndarray) -> None:
    """Plot cosine similarity distribution of news title embeddings."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(similarities, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(0.8, color="red", linestyle="--", linewidth=2, label="Threshold = 0.8")
    ax.set_title("Pairwise Cosine Similarity Distribution of News Title Embeddings")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_similarity_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: results/exp3_similarity_distribution.png")


if __name__ == "__main__":
    results = run_experiment_3()
