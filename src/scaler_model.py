"""
Scaler Model for Combined TS+NLP Market Regime Classification.

The Scaler learns adaptive weights (w_1, w_2) to combine:
  P_t = w_{1,t} * P_{1,t} + w_{2,t} * P_{2,t}

Architecture: 5-layer MLP with GeLU activations (~0.7M parameters).
Input: concatenated [P_{1,t}, P_{2,t}] of dimension 2*S.
Output: (w_1, w_2) via softmax, ensuring w_1 + w_2 = 1.

Reference: Exp6 — Scaler Model Training and Combined TS+NLP Evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adagrad
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from typing import Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Scaler Model Architecture
# ---------------------------------------------------------------------------

class ScalerModel(nn.Module):
    """
    Adaptive weight scaler for combining TS and NLP probability outputs.

    Architecture (targeting ~0.7M parameters for S=4):
      Input(2*S) → Linear(1024) → GELU → Linear(512) → GELU →
      Linear(256) → GELU → Linear(128) → GELU → Linear(2)
      Output: softmax(2) → (w_1, w_2) with w_1 + w_2 = 1

    Parameters
    ----------
    S : int
        Number of regimes. Input dimension = 2*S.
    """

    def __init__(self, S: int = 4) -> None:
        super().__init__()
        input_dim = 2 * S
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning adaptive weights.

        Parameters
        ----------
        x : torch.Tensor
            Concatenated [P_{1,t}, P_{2,t}], shape (batch, 2*S).

        Returns
        -------
        torch.Tensor
            Weights (w_1, w_2), shape (batch, 2). Sums to 1 per row.
        """
        raw = self.net(x)
        return torch.softmax(raw, dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ScalerDataset(Dataset):
    """
    Dataset for scaler model training.

    Parameters
    ----------
    P1 : np.ndarray
        TS model probabilities, shape (N, S).
    P2 : np.ndarray
        NLP model probabilities, shape (N, S).
    y : np.ndarray
        True regime labels, shape (N,).
    """

    def __init__(self, P1: np.ndarray, P2: np.ndarray, y: np.ndarray) -> None:
        self.P1 = torch.FloatTensor(P1)
        self.P2 = torch.FloatTensor(P2)
        self.y = torch.LongTensor(y)
        self.x = torch.cat([self.P1, self.P2], dim=-1)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.P1[idx], self.P2[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Training and Evaluation
# ---------------------------------------------------------------------------

def train_scaler_model(
    P1_train: np.ndarray,
    P2_train: np.ndarray,
    y_train: np.ndarray,
    S: int,
    random_state: int = 42,
    epochs: int = 100,
    batch_size: int = 16,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    device: Optional[str] = None,
) -> Dict:
    """
    Train the Scaler model to combine TS and NLP predictions.

    Loss: NLLLoss on combined probability P_t = w_1*P_1 + w_2*P_2.

    Parameters
    ----------
    P1_train : np.ndarray
        TS model probabilities on training set, shape (N_train, S).
    P2_train : np.ndarray
        NLP model probabilities on training set, shape (N_train, S).
    y_train : np.ndarray
        True labels for training set, shape (N_train,).
    S : int
        Number of regimes.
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
        Device.

    Returns
    -------
    Dict
        Results with keys: model, train_losses.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    model = ScalerModel(S=S).to(device)
    print(f"  ScalerModel parameters: {model.count_parameters():,}")

    optimizer = Adagrad(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.NLLLoss()

    train_ds = ScalerDataset(P1_train, P2_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    train_losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for x_batch, p1_batch, p2_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            p1_batch = p1_batch.to(device)
            p2_batch = p2_batch.to(device)
            y_batch = y_batch.to(device)

            weights = model(x_batch)  # (batch, 2)
            w1 = weights[:, 0:1]  # (batch, 1)
            w2 = weights[:, 1:2]  # (batch, 1)

            P_combined = w1 * p1_batch + w2 * p2_batch  # (batch, S)
            P_combined = P_combined / (P_combined.sum(dim=-1, keepdim=True) + 1e-8)

            log_P = torch.log(P_combined + 1e-8)
            loss = criterion(log_P, y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        if (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}")

    return {"model": model, "train_losses": train_losses}


def evaluate_combined_model(
    P1_test: np.ndarray,
    P2_test: np.ndarray,
    y_test: np.ndarray,
    scaler_model: ScalerModel,
    device: Optional[str] = None,
) -> Dict:
    """
    Evaluate the combined TS+NLP model on test set.

    Parameters
    ----------
    P1_test : np.ndarray
        TS model probabilities on test set, shape (N_test, S).
    P2_test : np.ndarray
        NLP model probabilities on test set, shape (N_test, S).
    y_test : np.ndarray
        True labels for test set, shape (N_test,).
    scaler_model : ScalerModel
        Trained scaler model.
    device : str, optional
        Device.

    Returns
    -------
    Dict
        Results with keys: acc, wF1, P_combined, weights, pred_labels.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    scaler_model.eval()
    with torch.no_grad():
        P1_t = torch.FloatTensor(P1_test).to(device)
        P2_t = torch.FloatTensor(P2_test).to(device)
        x = torch.cat([P1_t, P2_t], dim=-1)

        weights = scaler_model(x)  # (N_test, 2)
        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]

        P_combined = w1 * P1_t + w2 * P2_t
        P_combined = P_combined / (P_combined.sum(dim=-1, keepdim=True) + 1e-8)

    P_combined_np = P_combined.cpu().numpy()
    weights_np = weights.cpu().numpy()

    pred_labels = np.argmax(P_combined_np, axis=1)
    acc = accuracy_score(y_test, pred_labels)
    wF1 = f1_score(y_test, pred_labels, average="weighted", zero_division=0)

    print(f"  TS+NLP — Accuracy: {acc:.2%}, wF1: {wF1:.4f}")
    print(f"  Mean w1 (TS): {weights_np[:,0].mean():.3f}, Mean w2 (NLP): {weights_np[:,1].mean():.3f}")

    return {
        "acc": acc,
        "wF1": wF1,
        "P_combined": P_combined_np,
        "weights": weights_np,
        "pred_labels": pred_labels,
    }


def compute_improvement_ratios(
    ts_acc: float,
    ts_wF1: float,
    combined_acc: float,
    combined_wF1: float,
) -> Dict:
    """
    Compute improvement ratios of TS+NLP over TS baseline.

    Parameters
    ----------
    ts_acc : float
        TS model accuracy.
    ts_wF1 : float
        TS model weighted F1.
    combined_acc : float
        Combined model accuracy.
    combined_wF1 : float
        Combined model weighted F1.

    Returns
    -------
    Dict
        Improvement ratios: acc_uplift_pct, wF1_uplift_pct.
    """
    acc_uplift = (combined_acc - ts_acc) / max(ts_acc, 1e-8) * 100
    wF1_uplift = (combined_wF1 - ts_wF1) / max(ts_wF1, 1e-8) * 100

    return {
        "acc_uplift_pct": acc_uplift,
        "wF1_uplift_pct": wF1_uplift,
    }
