"""
News Scoring Model for Market-Moving News Classification.

Implements:
  - Significant day detection using 3-sigma rule on daily S&P 500 returns
  - Cross-source cosine similarity labeling using all-MiniLM-L6-v2 embeddings
  - Binary classification model (fine-tuned all-MiniLM-L6-v2) to predict market-mover probability q_{t,i}

Reference: Exp3 — News Scoring Dataset Construction and Scoring Model Training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adagrad
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from typing import List, Tuple, Dict, Optional
from pathlib import Path

# Module-level cache for SentenceTransformer to avoid repeated loading / rate limiting
_SENTENCE_TRANSFORMER_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Significant Day Detection
# ---------------------------------------------------------------------------

def find_significant_days(
    daily_df: pd.DataFrame,
    lookback: int = 21,
    sigma_multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    Identify significant market days using the 3-sigma rule.

    For each trading day t (starting from day lookback+1):
      r_window = r_{t-lookback} ... r_{t-1}  (lookback days, NOT including t)
      r_bar = mean(r_window)
      sigma_t = std(r_window, ddof=0)
      significant if |r_t - r_bar| >= sigma_multiplier * sigma_t

    Parameters
    ----------
    daily_df : pd.DataFrame
        DataFrame with column 'r_t' (daily returns), DatetimeIndex.
    lookback : int
        Number of previous days for rolling window. Default 21.
    sigma_multiplier : float
        Sigma threshold multiplier. Default 3.0.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [r_t, r_bar, sigma_t, is_significant].
        All trading days included; is_significant=True for significant days.
    """
    r_arr = daily_df["r_t"].values
    dates = daily_df.index
    N = len(r_arr)

    r_bar_arr = np.full(N, np.nan)
    sigma_arr = np.full(N, np.nan)
    is_sig = np.zeros(N, dtype=bool)

    for i in range(lookback, N):
        window = r_arr[i - lookback : i]  # lookback days, NOT including i
        r_bar = np.mean(window)
        sigma = np.std(window, ddof=0)
        r_bar_arr[i] = r_bar
        sigma_arr[i] = sigma
        if sigma > 0:
            is_sig[i] = abs(r_arr[i] - r_bar) >= sigma_multiplier * sigma

    result = pd.DataFrame(
        {
            "r_t": r_arr,
            "r_bar": r_bar_arr,
            "sigma_t": sigma_arr,
            "is_significant": is_sig,
        },
        index=dates,
    )
    return result


# ---------------------------------------------------------------------------
# Synthetic News Dataset (for reproducibility without premium sources)
# ---------------------------------------------------------------------------

def generate_synthetic_news_dataset(
    sig_days_df: pd.DataFrame,
    train_start: str = "2016-01-01",
    train_end: str = "2018-12-31",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic news dataset for significant days.

    Since premium news sources (Bloomberg, CNBC) are not freely accessible,
    this function generates synthetic news items that simulate the structure
    of the S1 dataset. Each significant day gets 2-5 synthetic news items
    from 2 different "sources", with labels based on return magnitude.

    In production, replace this with actual news from GDELT/NewsAPI.

    Parameters
    ----------
    sig_days_df : pd.DataFrame
        Significant days DataFrame with columns [r_t, is_significant].
    train_start : str
        Training period start date.
    train_end : str
        Training period end date.
    random_state : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Synthetic news dataset with columns [date, source, title, body, label].
    """
    rng = np.random.RandomState(random_state)

    sig_days = sig_days_df[sig_days_df["is_significant"]].copy()
    sig_days = sig_days.loc[train_start:train_end]

    MARKET_TEMPLATES_POS = [
        "S&P 500 surges as {event} boosts investor confidence",
        "Stock market rallies sharply following {event}",
        "Equities climb on {event} optimism",
        "Wall Street gains as {event} drives buying",
        "Markets soar after {event} announcement",
    ]
    MARKET_TEMPLATES_NEG = [
        "S&P 500 plunges amid {event} fears",
        "Stock market tumbles as {event} rattles investors",
        "Equities fall sharply on {event} concerns",
        "Wall Street drops following {event} shock",
        "Markets crash as {event} triggers selloff",
    ]
    NEUTRAL_TEMPLATES = [
        "Company earnings report shows mixed results",
        "Analyst upgrades tech sector outlook",
        "Federal Reserve minutes released today",
        "Economic data shows moderate growth",
        "Quarterly GDP figures released by government",
    ]
    EVENTS = [
        "Federal Reserve rate decision",
        "jobs report",
        "inflation data",
        "geopolitical tensions",
        "earnings season",
        "trade war escalation",
        "pandemic concerns",
        "banking sector stress",
        "oil price shock",
        "currency crisis",
    ]
    SOURCES = ["Bloomberg", "CNBC", "Reuters", "BBC", "Investing.com"]

    records = []
    for date, row in sig_days.iterrows():
        r_t = row["r_t"]
        n_news = rng.randint(3, 7)
        event = rng.choice(EVENTS)

        for i in range(n_news):
            source = rng.choice(SOURCES)
            is_market_mover = abs(r_t) > 0.015  # large moves → market mover

            if is_market_mover:
                if r_t > 0:
                    title = rng.choice(MARKET_TEMPLATES_POS).format(event=event)
                else:
                    title = rng.choice(MARKET_TEMPLATES_NEG).format(event=event)
                label = 1
            else:
                title = rng.choice(NEUTRAL_TEMPLATES)
                label = 0

            # Add some noise to labels
            if rng.random() < 0.1:
                label = 1 - label

            records.append(
                {
                    "date": date.date(),
                    "source": source,
                    "title": title,
                    "body": f"Market analysis: {title}. Investors reacted to {event}.",
                    "label": label,
                }
            )

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------------------
# Scoring Model Architecture
# ---------------------------------------------------------------------------

class ScoringModel(nn.Module):
    """
    Binary classification model for market-moving news detection.

    Architecture: Sentence embedding (384-dim) → Linear(384→128) → ReLU → Linear(128→1)
    Uses all-MiniLM-L6-v2 embeddings as input features.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension from sentence transformer. Default 384.
    """

    def __init__(self, embed_dim: int = 384) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        embeddings : torch.Tensor
            Pre-computed sentence embeddings, shape (batch, embed_dim).

        Returns
        -------
        torch.Tensor
            Raw logits, shape (batch, 1).
        """
        return self.classifier(embeddings)

    def predict_proba(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probabilities."""
        return torch.sigmoid(self.forward(embeddings))


class NewsEmbeddingDataset(Dataset):
    """
    Dataset of pre-computed news embeddings with binary labels.

    Parameters
    ----------
    embeddings : np.ndarray
        Shape (N, embed_dim).
    labels : np.ndarray
        Binary labels, shape (N,).
    """

    def __init__(self, embeddings: np.ndarray, labels: np.ndarray) -> None:
        self.embeddings = torch.FloatTensor(embeddings)
        self.labels = torch.FloatTensor(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.embeddings[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

def embed_news_titles(
    titles: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32,
) -> np.ndarray:
    """
    Embed news titles using all-MiniLM-L6-v2 sentence transformer.

    # Using sentence_transformers.SentenceTransformer — Context7 confirmed

    Parameters
    ----------
    titles : List[str]
        List of news title strings.
    model_name : str
        Sentence transformer model name.
    batch_size : int
        Encoding batch size.

    Returns
    -------
    np.ndarray
        Normalized embeddings, shape (N, 384).
    """
    from sentence_transformers import SentenceTransformer

    # Use cached model to avoid repeated HuggingFace downloads / rate limiting
    if model_name not in _SENTENCE_TRANSFORMER_CACHE:
        _SENTENCE_TRANSFORMER_CACHE[model_name] = SentenceTransformer(model_name)
    embed_model = _SENTENCE_TRANSFORMER_CACHE[model_name]

    embeddings = embed_model.encode(
        titles,
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def label_by_cross_source_similarity(
    news_df: pd.DataFrame,
    embeddings: np.ndarray,
    similarity_threshold: float = 0.8,
) -> np.ndarray:
    """
    Label news items as market-moving based on cross-source cosine similarity.

    A news item i is labeled 1 (market-moving) if any cross-source pair (i,j)
    has cosine similarity > threshold. Since embeddings are L2-normalized,
    cosine similarity = dot product.

    Parameters
    ----------
    news_df : pd.DataFrame
        DataFrame with columns [date, source, title].
    embeddings : np.ndarray
        L2-normalized embeddings, shape (N, 384).
    similarity_threshold : float
        Cosine similarity threshold. Default 0.8.

    Returns
    -------
    np.ndarray
        Binary label array, shape (N,).
    """
    labels = np.zeros(len(news_df), dtype=np.int32)

    for date, group in news_df.groupby("date"):
        indices = group.index.tolist()
        sources = group["source"].values

        if len(set(sources)) < 2:
            continue  # need at least 2 sources

        for i_pos, i_idx in enumerate(indices):
            for j_pos, j_idx in enumerate(indices):
                if i_pos >= j_pos:
                    continue
                if sources[i_pos] == sources[j_pos]:
                    continue  # same source, skip

                # Cosine similarity (dot product of normalized vectors)
                sim = float(np.dot(embeddings[i_pos], embeddings[j_pos]))
                if sim > similarity_threshold:
                    labels[news_df.index.get_loc(i_idx)] = 1
                    labels[news_df.index.get_loc(j_idx)] = 1

    return labels


def train_scoring_model(
    news_df: pd.DataFrame,
    random_state: int = 42,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    device: Optional[str] = None,
) -> Dict:
    """
    Train the binary scoring model on labeled news dataset.

    Uses pre-computed embeddings from all-MiniLM-L6-v2 as features.
    Handles class imbalance with pos_weight in BCEWithLogitsLoss.

    Parameters
    ----------
    news_df : pd.DataFrame
        Labeled news DataFrame with columns [title, label].
    random_state : int
        Random seed.
    epochs : int
        Training epochs.
    batch_size : int
        Mini-batch size.
    lr : float
        Adagrad learning rate.
    weight_decay : float
        Adagrad weight decay.
    device : str, optional
        'cuda' or 'cpu'.

    Returns
    -------
    Dict
        Results with keys: model, accuracy, f1, precision, recall, embeddings.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    print("  Embedding news titles...")
    titles = news_df["title"].tolist()
    embeddings = embed_news_titles(titles)

    labels = news_df["label"].values.astype(np.float32)

    # Train/val split
    train_idx, val_idx = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=random_state, shuffle=True
    )

    X_train = embeddings[train_idx]
    X_val = embeddings[val_idx]
    y_train = labels[train_idx]
    y_val = labels[val_idx]

    # Class imbalance weight
    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    pos_weight = torch.tensor([neg_count / max(pos_count, 1)]).to(device)

    train_ds = NewsEmbeddingDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = ScoringModel(embed_dim=embeddings.shape[1]).to(device)
    optimizer = Adagrad(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Training loop
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for emb_batch, label_batch in train_loader:
            emb_batch = emb_batch.to(device)
            label_batch = label_batch.to(device).unsqueeze(1)

            logits = model(emb_batch)
            loss = criterion(logits, label_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1}/{epochs}: loss={epoch_loss/len(train_loader):.4f}")

    # Validation
    model.eval()
    with torch.no_grad():
        X_val_t = torch.FloatTensor(X_val).to(device)
        probs = model.predict_proba(X_val_t).cpu().numpy().flatten()

    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y_val, preds)
    f1 = f1_score(y_val, preds, zero_division=0)
    prec = precision_score(y_val, preds, zero_division=0)
    rec = recall_score(y_val, preds, zero_division=0)

    print(f"  Scoring Model — Acc: {acc:.2%}, F1: {f1:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}")

    return {
        "model": model,
        "accuracy": acc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "embeddings": embeddings,
        "labels": labels,
    }


def score_news_items(
    titles: List[str],
    scoring_model: ScoringModel,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Compute market-mover probability q_{t,i} for a list of news titles.

    Parameters
    ----------
    titles : List[str]
        News title strings.
    scoring_model : ScoringModel
        Trained scoring model.
    device : str, optional
        Device for inference.

    Returns
    -------
    np.ndarray
        Probability array q_{t,i} ∈ (0,1), shape (N,).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    embeddings = embed_news_titles(titles)
    scoring_model.eval()
    with torch.no_grad():
        emb_t = torch.FloatTensor(embeddings).to(device)
        probs = scoring_model.predict_proba(emb_t).cpu().numpy().flatten()
    return probs
