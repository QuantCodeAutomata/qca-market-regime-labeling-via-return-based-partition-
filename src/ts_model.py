"""
Time-Series (TS) Baseline Model for Market Regime Classification.

Architecture: LSTM (2 layers, hidden=256) + 4 linear layers with GeLU activations.
Trained with Adagrad optimizer (lr=5e-3, weight_decay=1e-2).
Targets: next-month regime label S_{t+1}.

Reference: Exp4 — TS Baseline Model Training and Evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adagrad
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from typing import Tuple, Dict, Optional
import pickle


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

class TSModel(nn.Module):
    """
    LSTM + 4-layer linear GeLU network for regime classification.

    Architecture targeting ~0.6-0.8M parameters:
      - LSTM: input_dim → hidden_dim, 2 layers
      - Head: hidden_dim → 256 → 128 → 64 → num_regimes (4 GeLU layers)

    Parameters
    ----------
    input_dim : int
        Number of input features per time step.
    hidden_dim : int
        LSTM hidden state dimension.
    num_regimes : int
        Number of output classes (S=4 or S=6).
    dropout : float
        Dropout rate between LSTM layers.
    """

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 256,
        num_regimes: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        # 4 linear layers with GeLU activations
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_regimes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Logits of shape (batch, num_regimes).
        """
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # (batch, hidden_dim)
        return self.head(last_hidden)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities."""
        return torch.softmax(self.forward(x), dim=-1)

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RegimeDataset(Dataset):
    """
    PyTorch Dataset for regime classification.

    Each sample is (X_t, y_t) where X_t is a feature vector and y_t is the
    next-month regime label.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape (N, input_dim).
    y : np.ndarray
        Label array, shape (N,).
    seq_len : int
        Sequence length for LSTM input. Default 1.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = 1) -> None:
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].unsqueeze(0)  # (1, input_dim) → seq_len=1
        return x, self.y[idx]


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------

def build_ts_features(
    monthly_df: pd.DataFrame,
    sigma_df: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """
    Build time-series feature matrix X_t.

    Features (10 total):
      [R_t, R_{t-1}, R_{t-2}, R_{t-3},
       CR_t, CR_{t-1}, CR_{t-2},
       sigma_t, sigma_{t-1}, sigma_{t-2}]

    Parameters
    ----------
    monthly_df : pd.DataFrame
        Monthly data with columns [R_t, CR_t], DatetimeIndex.
    sigma_df : pd.DataFrame, optional
        Monthly sigma with column [sigma_t], DatetimeIndex.
        If None, sigma features are set to 0.

    Returns
    -------
    Tuple[np.ndarray, pd.DatetimeIndex]
        Feature matrix (N, 10) and corresponding date index.
    """
    df = monthly_df.copy()

    # Lagged returns
    df["R_t_1"] = df["R_t"].shift(1)
    df["R_t_2"] = df["R_t"].shift(2)
    df["R_t_3"] = df["R_t"].shift(3)

    # Lagged cumulative returns
    df["CR_t_1"] = df["CR_t"].shift(1)
    df["CR_t_2"] = df["CR_t"].shift(2)

    # Merge sigma if available
    if sigma_df is not None:
        df = df.join(sigma_df[["sigma_t"]], how="left")
        df["sigma_t"] = df["sigma_t"].fillna(0.0)
    else:
        df["sigma_t"] = 0.0

    df["sigma_t_1"] = df["sigma_t"].shift(1).fillna(0.0)
    df["sigma_t_2"] = df["sigma_t"].shift(2).fillna(0.0)

    feature_cols = [
        "R_t", "R_t_1", "R_t_2", "R_t_3",
        "CR_t", "CR_t_1", "CR_t_2",
        "sigma_t", "sigma_t_1", "sigma_t_2",
    ]

    df = df.dropna(subset=["R_t_3", "CR_t_2"])  # need at least 3 lags
    X = df[feature_cols].values.astype(np.float32)
    return X, df.index


# ---------------------------------------------------------------------------
# Training and Evaluation
# ---------------------------------------------------------------------------

def train_ts_model(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    S: int,
    eval_start: str = "2019-01-01",
    eval_end: str = "2024-02-01",
    test_size: float = 0.2,
    random_state: int = 42,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    hidden_dim: int = 256,
    device: Optional[str] = None,
) -> Dict:
    """
    Train the TS model and evaluate on test set.

    Uses random (non-temporal) 80/20 train/test split on the evaluation period
    January 2019 to January 2024, as specified in the paper.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (N, 10).
    y : np.ndarray
        Label array (N,), values in {0,...,S-1}.
    dates : pd.DatetimeIndex
        Date index corresponding to X and y.
    S : int
        Number of regimes.
    eval_start : str
        Start of evaluation period.
    eval_end : str
        End of evaluation period.
    test_size : float
        Fraction for test set. Default 0.2.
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
    hidden_dim : int
        LSTM hidden dimension.
    device : str, optional
        'cuda' or 'cpu'. Auto-detected if None.

    Returns
    -------
    Dict
        Results dict with keys: acc, wF1, P1t_test, P1t_train, y_test, y_train,
        train_idx, test_idx, scaler, model.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    # Filter to evaluation period
    eval_mask = (dates >= eval_start) & (dates < eval_end)
    X_eval = X[eval_mask]
    y_eval = y[eval_mask]
    eval_dates = dates[eval_mask]

    N_eval = len(X_eval)
    all_indices = np.arange(N_eval)

    # Random 80/20 split (non-temporal, as per paper)
    train_idx, test_idx = train_test_split(
        all_indices, test_size=test_size, random_state=random_state, shuffle=True
    )

    X_train_raw = X_eval[train_idx]
    X_test_raw = X_eval[test_idx]
    y_train = y_eval[train_idx]
    y_test = y_eval[test_idx]

    # Normalize features (fit on train only)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)

    # DataLoaders
    train_ds = RegimeDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # Model
    model = TSModel(input_dim=X_train.shape[1], hidden_dim=hidden_dim, num_regimes=S)
    model = model.to(device)
    print(f"  TSModel parameters: {model.count_parameters():,}")

    optimizer = Adagrad(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs}: loss={epoch_loss/len(train_loader):.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        X_test_t = torch.FloatTensor(X_test).unsqueeze(1).to(device)
        P1t_test = model.predict_proba(X_test_t).cpu().numpy()

        X_train_t = torch.FloatTensor(X_train).unsqueeze(1).to(device)
        P1t_train = model.predict_proba(X_train_t).cpu().numpy()

    pred_test = np.argmax(P1t_test, axis=1)
    acc = accuracy_score(y_test, pred_test)
    wF1 = f1_score(y_test, pred_test, average="weighted", zero_division=0)

    # Last-state baseline
    # For random split, last-state baseline uses the label at the previous time step
    # We approximate by checking regime persistence in the eval period
    y_eval_sorted = y_eval[np.argsort(eval_dates[all_indices])]
    last_state_preds = np.roll(y_eval_sorted, 1)
    last_state_preds[0] = y_eval_sorted[0]
    last_state_acc = accuracy_score(y_eval_sorted[1:], last_state_preds[1:])

    print(f"  Last-state baseline accuracy: {last_state_acc:.2%}")
    print(f"  TS Model — Accuracy: {acc:.2%}, wF1: {wF1:.4f}")

    return {
        "acc": acc,
        "wF1": wF1,
        "P1t_test": P1t_test,
        "P1t_train": P1t_train,
        "y_test": y_test,
        "y_train": y_train,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "scaler": scaler,
        "model": model,
        "last_state_acc": last_state_acc,
        "eval_dates": eval_dates,
    }
