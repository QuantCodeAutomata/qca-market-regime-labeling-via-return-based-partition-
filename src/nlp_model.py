"""
NLP Probability Model for Market Regime Classification.

Implements:
  - FinBERT selector: filters news with max(p_pos, p_neg) > 0.7
  - FinBERT probability model: fine-tuned for S-class regime classification
  - NLP aggregation: P_{2,t} = sum_{i in I_t} q_{t,i} * FB_chi(Z_{t,i})

Reference: Exp5 — NLP Probability Model Training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adagrad
from typing import List, Dict, Optional, Tuple
from pathlib import Path


FINBERT_MODEL = "ProsusAI/finbert"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# FinBERT Selector
# ---------------------------------------------------------------------------

def apply_finbert_selector(
    news_items: List[str],
    threshold: float = 0.7,
    batch_size: int = 16,
    device: Optional[str] = None,
) -> Tuple[List[int], List[Dict]]:
    """
    Apply FinBERT selector to filter informative news.

    Keeps news where max(p_positive, p_negative) > threshold.
    FinBERT is run in eval mode (non-trainable).

    # Using transformers pipeline with ProsusAI/finbert — Context7 confirmed

    Parameters
    ----------
    news_items : List[str]
        List of news text strings (title + body).
    threshold : float
        Sentiment probability threshold. Default 0.7.
    batch_size : int
        Inference batch size.
    device : str, optional
        Device for inference.

    Returns
    -------
    Tuple[List[int], List[Dict]]
        (passing_indices, sentiment_scores_list)
        passing_indices: indices of news items that pass the filter.
        sentiment_scores_list: list of dicts with p_positive, p_negative, p_neutral.
    """
    from transformers import pipeline

    if device is None:
        device = DEVICE

    selector = pipeline(
        "text-classification",
        model=FINBERT_MODEL,
        return_all_scores=True,
        device=0 if device == "cuda" else -1,
    )

    passing_indices = []
    all_scores = []

    for i in range(0, len(news_items), batch_size):
        batch = news_items[i : i + batch_size]
        # Truncate to avoid token limit issues
        batch_truncated = [text[:512] for text in batch]

        try:
            results = selector(batch_truncated)
        except Exception as e:
            print(f"  Selector error on batch {i}: {e}")
            results = [[{"label": "neutral", "score": 1.0}] * 3] * len(batch)

        for j, scores_list in enumerate(results):
            scores_dict = {s["label"].lower(): s["score"] for s in scores_list}
            p_pos = scores_dict.get("positive", 0.0)
            p_neg = scores_dict.get("negative", 0.0)
            p_neu = scores_dict.get("neutral", 0.0)

            all_scores.append({"p_positive": p_pos, "p_negative": p_neg, "p_neutral": p_neu})

            if max(p_pos, p_neg) > threshold:
                passing_indices.append(i + j)

    return passing_indices, all_scores


# ---------------------------------------------------------------------------
# FinBERT Probability Model
# ---------------------------------------------------------------------------

class FinBERTProbModel(nn.Module):
    """
    Fine-tuned FinBERT for S-class market regime classification.

    Uses ProsusAI/finbert as backbone (~110M parameters) with a new
    classification head for S regime classes.

    Parameters
    ----------
    num_regimes : int
        Number of output classes (S=4 or S=6).
    """

    def __init__(self, num_regimes: int = 4) -> None:
        super().__init__()
        from transformers import AutoModelForSequenceClassification

        self.model = AutoModelForSequenceClassification.from_pretrained(
            FINBERT_MODEL,
            num_labels=num_regimes,
            ignore_mismatched_sizes=True,
        )
        self.num_regimes = num_regimes

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        """Forward pass returning logits."""
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.model(**kwargs)
        return outputs.logits

    def predict_proba(self, input_ids, attention_mask, token_type_ids=None):
        """Return softmax probabilities over S regimes."""
        logits = self.forward(input_ids, attention_mask, token_type_ids)
        return torch.softmax(logits, dim=-1)

    def parameters(self, recurse=True):
        return self.model.parameters(recurse=recurse)

    def train(self, mode=True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self

    def to(self, device):
        self.model = self.model.to(device)
        return self

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict, strict=True):
        return self.model.load_state_dict(state_dict, strict=strict)


# ---------------------------------------------------------------------------
# Lightweight NLP Model (fallback for resource-constrained environments)
# ---------------------------------------------------------------------------

class LightweightNLPModel(nn.Module):
    """
    Lightweight NLP model using sentence embeddings + MLP for regime classification.

    Used as fallback when FinBERT fine-tuning is not feasible due to compute constraints.
    Uses pre-computed all-MiniLM-L6-v2 embeddings (384-dim) as input.

    Parameters
    ----------
    embed_dim : int
        Input embedding dimension. Default 384.
    num_regimes : int
        Number of output classes.
    """

    def __init__(self, embed_dim: int = 384, num_regimes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_regimes),
        )
        self.num_regimes = num_regimes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# NLP Aggregation
# ---------------------------------------------------------------------------

def compute_nlp_prediction(
    news_embeddings: np.ndarray,
    q_scores: np.ndarray,
    nlp_model: LightweightNLPModel,
    S: int,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Compute NLP prediction P_{2,t} for one month.

    Formula: P_{2,t} = sum_{i in I_t} q_{t,i} * FB_chi(Z_{t,i})
    Normalized to sum to 1.

    Parameters
    ----------
    news_embeddings : np.ndarray
        Embeddings for informative news items, shape (|I_t|, embed_dim).
    q_scores : np.ndarray
        Market-mover scores q_{t,i}, shape (|I_t|,).
    nlp_model : LightweightNLPModel
        Trained NLP model.
    S : int
        Number of regimes.
    device : str, optional
        Device for inference.

    Returns
    -------
    np.ndarray
        Probability vector P_{2,t}, shape (S,). Sums to 1.
    """
    if device is None:
        device = DEVICE

    if len(news_embeddings) == 0:
        return np.ones(S) / S  # uniform distribution for empty I_t

    nlp_model.eval()
    with torch.no_grad():
        emb_t = torch.FloatTensor(news_embeddings).to(device)
        probs = nlp_model.predict_proba(emb_t).cpu().numpy()  # (|I_t|, S)

    q = q_scores.reshape(-1, 1)  # (|I_t|, 1)
    P2t = (q * probs).sum(axis=0)  # (S,)
    P2t = P2t / (P2t.sum() + 1e-8)  # normalize
    return P2t


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

def train_nlp_model(
    monthly_news: Dict[str, List[str]],
    monthly_labels: Dict[str, int],
    monthly_q_scores: Dict[str, np.ndarray],
    monthly_embeddings: Dict[str, np.ndarray],
    S: int,
    train_months: List[str],
    random_state: int = 42,
    epochs: int = 15,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    device: Optional[str] = None,
) -> Dict:
    """
    Train the lightweight NLP model for regime classification.

    For each training month t:
      - Compute P_{2,t} = weighted sum of per-news regime probabilities
      - Compute loss against label[t+1]
      - Backpropagate through the NLP model

    Parameters
    ----------
    monthly_news : Dict[str, List[str]]
        Month key → list of news text strings.
    monthly_labels : Dict[str, int]
        Month key → regime label (next month's label).
    monthly_q_scores : Dict[str, np.ndarray]
        Month key → q scores for informative news.
    monthly_embeddings : Dict[str, np.ndarray]
        Month key → embeddings for informative news.
    S : int
        Number of regimes.
    train_months : List[str]
        List of month keys for training.
    random_state : int
        Random seed.
    epochs : int
        Training epochs.
    lr : float
        Adagrad learning rate.
    weight_decay : float
        Adagrad weight decay.
    device : str, optional
        Device.

    Returns
    -------
    Dict
        Results with keys: model, train_losses.
    """
    if device is None:
        device = DEVICE

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    model = LightweightNLPModel(embed_dim=384, num_regimes=S).to(device)
    print(f"  NLP Model parameters: {model.count_parameters():,}")

    optimizer = Adagrad(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.NLLLoss()

    train_losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_skipped = 0

        for month_key in train_months:
            if month_key not in monthly_labels:
                continue
            if month_key not in monthly_embeddings:
                n_skipped += 1
                continue

            embs = monthly_embeddings[month_key]
            q_scores = monthly_q_scores.get(month_key, np.ones(len(embs)))
            target_label = monthly_labels[month_key]

            if len(embs) == 0:
                n_skipped += 1
                continue

            # Compute P_{2,t}
            emb_t = torch.FloatTensor(embs).to(device)
            probs = model.predict_proba(emb_t)  # (|I_t|, S)

            q_t = torch.FloatTensor(q_scores).to(device).unsqueeze(1)  # (|I_t|, 1)
            P2t = (q_t * probs).sum(dim=0)  # (S,)
            P2t = P2t / (P2t.sum() + 1e-8)

            target = torch.tensor([target_label], dtype=torch.long).to(device)
            log_P2t = torch.log(P2t.unsqueeze(0) + 1e-8)
            loss = criterion(log_P2t, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(len(train_months) - n_skipped, 1)
        train_losses.append(avg_loss)

        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f} (skipped {n_skipped} months)")

    return {"model": model, "train_losses": train_losses}


def generate_monthly_nlp_predictions(
    monthly_embeddings: Dict[str, np.ndarray],
    monthly_q_scores: Dict[str, np.ndarray],
    nlp_model: LightweightNLPModel,
    months: List[str],
    S: int,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Generate P_{2,t} predictions for a list of months.

    Parameters
    ----------
    monthly_embeddings : Dict[str, np.ndarray]
        Month key → embeddings for informative news.
    monthly_q_scores : Dict[str, np.ndarray]
        Month key → q scores.
    nlp_model : LightweightNLPModel
        Trained NLP model.
    months : List[str]
        Ordered list of month keys.
    S : int
        Number of regimes.
    device : str, optional
        Device.

    Returns
    -------
    np.ndarray
        P_{2,t} array, shape (len(months), S).
    """
    if device is None:
        device = DEVICE

    P2t_all = np.zeros((len(months), S))

    for i, month_key in enumerate(months):
        embs = monthly_embeddings.get(month_key, np.array([]))
        q_scores = monthly_q_scores.get(month_key, np.array([]))

        if len(embs) == 0:
            P2t_all[i] = np.ones(S) / S  # uniform
        else:
            P2t_all[i] = compute_nlp_prediction(embs, q_scores, nlp_model, S, device)

    return P2t_all


# ---------------------------------------------------------------------------
# Synthetic News Generation for Experiments
# ---------------------------------------------------------------------------

def generate_synthetic_monthly_news(
    dates: pd.DatetimeIndex,
    monthly_returns: np.ndarray,
    random_state: int = 42,
) -> Dict[str, List[str]]:
    """
    Generate synthetic monthly news for the evaluation period.

    Creates news items that correlate with market returns to simulate
    the information content of real financial news.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Monthly date index.
    monthly_returns : np.ndarray
        Monthly returns aligned with dates.
    random_state : int
        Random seed.

    Returns
    -------
    Dict[str, List[str]]
        Month key (YYYY-MM) → list of news text strings.
    """
    rng = np.random.RandomState(random_state)

    BULL_NEWS = [
        "S&P 500 reaches new all-time high as economic data beats expectations",
        "Stock market rallies on strong corporate earnings and GDP growth",
        "Federal Reserve signals accommodative policy boosting equities",
        "Technology sector leads market gains amid innovation optimism",
        "Consumer confidence surges driving broad market rally",
        "Employment data shows robust job creation supporting bull market",
        "Trade deal progress lifts investor sentiment across sectors",
    ]
    BEAR_NEWS = [
        "S&P 500 falls sharply as recession fears grip markets",
        "Stock market selloff intensifies on weak economic indicators",
        "Federal Reserve rate hikes trigger broad equity decline",
        "Credit market stress spreads to equity markets causing selloff",
        "Geopolitical tensions escalate sending stocks lower",
        "Inflation data worse than expected hammers stock valuations",
        "Banking sector turmoil spreads fear across financial markets",
    ]
    NEUTRAL_NEWS = [
        "Markets trade sideways as investors await key economic data",
        "Mixed earnings season leaves stocks little changed",
        "Sector rotation continues as growth and value trade places",
        "Volatility remains subdued in quiet trading session",
        "Analysts revise year-end targets amid uncertain outlook",
    ]

    monthly_news = {}
    for i, (date, ret) in enumerate(zip(dates, monthly_returns)):
        month_key = date.strftime("%Y-%m")
        n_news = rng.randint(3, 8)

        news_list = []
        for _ in range(n_news):
            if ret > 0.02:  # strong bull
                text = rng.choice(BULL_NEWS)
            elif ret < -0.02:  # strong bear
                text = rng.choice(BEAR_NEWS)
            elif ret > 0.005:  # mild bull
                text = rng.choice(BULL_NEWS) if rng.random() > 0.4 else rng.choice(NEUTRAL_NEWS)
            elif ret < -0.005:  # mild bear
                text = rng.choice(BEAR_NEWS) if rng.random() > 0.4 else rng.choice(NEUTRAL_NEWS)
            else:
                text = rng.choice(NEUTRAL_NEWS)
            news_list.append(text)

        monthly_news[month_key] = news_list

    return monthly_news
