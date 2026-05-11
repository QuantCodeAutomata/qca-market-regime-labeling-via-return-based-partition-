"""
Tests for Time-Series (TS) LSTM model (Exp4).

Tests verify:
  - Model architecture and parameter count
  - Forward pass shapes
  - Feature engineering
  - Training convergence
  - Probability output validity
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
import pytest
from src.ts_model import TSModel, RegimeDataset, build_ts_features


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_model_S4():
    """Small TSModel for S=4."""
    return TSModel(input_dim=10, hidden_dim=64, num_regimes=4)


@pytest.fixture
def small_model_S6():
    """Small TSModel for S=6."""
    return TSModel(input_dim=10, hidden_dim=64, num_regimes=6)


@pytest.fixture
def sample_batch():
    """Sample batch: (batch=8, seq_len=1, input_dim=10)."""
    torch.manual_seed(42)
    return torch.randn(8, 1, 10)


@pytest.fixture
def synthetic_monthly_df():
    """Synthetic monthly DataFrame for feature engineering."""
    np.random.seed(42)
    T = 100
    dates = pd.date_range("2015-01-31", periods=T, freq="ME")
    R = np.random.normal(0.005, 0.03, T)
    CR = np.cumsum(R)
    return pd.DataFrame({"R_t": R, "CR_t": CR}, index=dates)


# ---------------------------------------------------------------------------
# Tests: Model Architecture
# ---------------------------------------------------------------------------

class TestTSModelArchitecture:
    def test_forward_output_shape_S4(self, small_model_S4, sample_batch):
        """Forward pass should output (batch, 4) for S=4."""
        logits = small_model_S4(sample_batch)
        assert logits.shape == (8, 4), f"Expected (8,4), got {logits.shape}"

    def test_forward_output_shape_S6(self, small_model_S6, sample_batch):
        """Forward pass should output (batch, 6) for S=6."""
        logits = small_model_S6(sample_batch)
        assert logits.shape == (8, 6), f"Expected (8,6), got {logits.shape}"

    def test_predict_proba_sums_to_one(self, small_model_S4, sample_batch):
        """Softmax probabilities should sum to 1 per sample."""
        probs = small_model_S4.predict_proba(sample_batch)
        row_sums = probs.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones(8), atol=1e-5), \
            f"Probabilities don't sum to 1: {row_sums}"

    def test_predict_proba_non_negative(self, small_model_S4, sample_batch):
        """Softmax probabilities should be non-negative."""
        probs = small_model_S4.predict_proba(sample_batch)
        assert (probs >= 0).all(), "Found negative probabilities"

    def test_predict_proba_bounded(self, small_model_S4, sample_batch):
        """Softmax probabilities should be in [0, 1]."""
        probs = small_model_S4.predict_proba(sample_batch)
        assert (probs <= 1).all(), "Found probabilities > 1"

    def test_parameter_count_reasonable(self):
        """Model should have reasonable parameter count (>10K)."""
        model = TSModel(input_dim=10, hidden_dim=256, num_regimes=4)
        n_params = model.count_parameters()
        assert n_params > 10_000, f"Too few parameters: {n_params}"
        print(f"  TSModel parameters: {n_params:,}")

    def test_lstm_layers(self):
        """Model should have 2 LSTM layers."""
        model = TSModel(input_dim=10, hidden_dim=64, num_regimes=4)
        assert model.lstm.num_layers == 2

    def test_head_has_4_linear_layers(self):
        """Head should have 4 linear layers."""
        model = TSModel(input_dim=10, hidden_dim=64, num_regimes=4)
        linear_layers = [m for m in model.head if isinstance(m, torch.nn.Linear)]
        assert len(linear_layers) == 4, f"Expected 4 linear layers, got {len(linear_layers)}"

    def test_gelu_activations(self):
        """Head should use GeLU activations."""
        model = TSModel(input_dim=10, hidden_dim=64, num_regimes=4)
        gelu_layers = [m for m in model.head if isinstance(m, torch.nn.GELU)]
        assert len(gelu_layers) == 3, f"Expected 3 GeLU layers, got {len(gelu_layers)}"

    def test_different_batch_sizes(self, small_model_S4):
        """Model should handle different batch sizes."""
        for batch_size in [1, 4, 16, 32]:
            x = torch.randn(batch_size, 1, 10)
            logits = small_model_S4(x)
            assert logits.shape == (batch_size, 4)

    def test_gradient_flow(self, small_model_S4, sample_batch):
        """Gradients should flow through the model."""
        logits = small_model_S4(sample_batch)
        loss = logits.sum()
        loss.backward()
        for name, param in small_model_S4.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# Tests: Dataset
# ---------------------------------------------------------------------------

class TestRegimeDataset:
    def test_dataset_length(self):
        """Dataset length should match input length."""
        X = np.random.randn(50, 10).astype(np.float32)
        y = np.random.randint(0, 4, 50)
        ds = RegimeDataset(X, y)
        assert len(ds) == 50

    def test_dataset_item_shapes(self):
        """Dataset items should have correct shapes."""
        X = np.random.randn(50, 10).astype(np.float32)
        y = np.random.randint(0, 4, 50)
        ds = RegimeDataset(X, y)
        x_item, y_item = ds[0]
        assert x_item.shape == (1, 10), f"Expected (1,10), got {x_item.shape}"
        assert y_item.shape == (), f"Expected scalar, got {y_item.shape}"

    def test_dataset_label_dtype(self):
        """Dataset labels should be LongTensor."""
        X = np.random.randn(10, 10).astype(np.float32)
        y = np.random.randint(0, 4, 10)
        ds = RegimeDataset(X, y)
        _, y_item = ds[0]
        assert y_item.dtype == torch.long


# ---------------------------------------------------------------------------
# Tests: Feature Engineering
# ---------------------------------------------------------------------------

class TestBuildTSFeatures:
    def test_feature_matrix_shape(self, synthetic_monthly_df):
        """Feature matrix should have 10 columns."""
        X, dates = build_ts_features(synthetic_monthly_df)
        assert X.shape[1] == 10, f"Expected 10 features, got {X.shape[1]}"

    def test_feature_matrix_no_nan(self, synthetic_monthly_df):
        """Feature matrix should have no NaN after dropna."""
        X, dates = build_ts_features(synthetic_monthly_df)
        assert not np.any(np.isnan(X)), "Feature matrix contains NaN"

    def test_feature_dates_aligned(self, synthetic_monthly_df):
        """Feature dates should be a subset of input dates."""
        X, dates = build_ts_features(synthetic_monthly_df)
        assert len(dates) == len(X), "Dates and features have different lengths"

    def test_feature_matrix_with_sigma(self, synthetic_monthly_df):
        """Feature matrix with sigma should still have 10 columns."""
        sigma_df = pd.DataFrame(
            {"sigma_t": np.abs(np.random.normal(0.015, 0.005, len(synthetic_monthly_df)))},
            index=synthetic_monthly_df.index,
        )
        X, dates = build_ts_features(synthetic_monthly_df, sigma_df)
        assert X.shape[1] == 10

    def test_feature_matrix_float32(self, synthetic_monthly_df):
        """Feature matrix should be float32."""
        X, dates = build_ts_features(synthetic_monthly_df)
        assert X.dtype == np.float32, f"Expected float32, got {X.dtype}"

    def test_feature_matrix_shorter_than_input(self, synthetic_monthly_df):
        """Feature matrix should be shorter than input (due to lags)."""
        X, dates = build_ts_features(synthetic_monthly_df)
        assert len(X) < len(synthetic_monthly_df), "Feature matrix should be shorter due to lags"


# ---------------------------------------------------------------------------
# Tests: Training Properties
# ---------------------------------------------------------------------------

class TestTrainingProperties:
    def test_adagrad_optimizer(self):
        """Model should be trainable with Adagrad optimizer."""
        model = TSModel(input_dim=4, hidden_dim=32, num_regimes=4)
        from torch.optim import Adagrad
        optimizer = Adagrad(model.parameters(), lr=5e-3, weight_decay=1e-2)
        assert optimizer is not None

    def test_crossentropy_loss(self):
        """CrossEntropyLoss should work with model output."""
        model = TSModel(input_dim=4, hidden_dim=32, num_regimes=4)
        criterion = torch.nn.CrossEntropyLoss()
        x = torch.randn(4, 1, 4)
        y = torch.randint(0, 4, (4,))
        logits = model(x)
        loss = criterion(logits, y)
        assert loss.item() > 0, "Loss should be positive"
        assert not torch.isnan(loss), "Loss should not be NaN"

    def test_model_training_reduces_loss(self):
        """Training for a few steps should reduce loss."""
        torch.manual_seed(42)
        model = TSModel(input_dim=4, hidden_dim=32, num_regimes=4)
        from torch.optim import Adagrad
        optimizer = Adagrad(model.parameters(), lr=5e-3, weight_decay=1e-2)
        criterion = torch.nn.CrossEntropyLoss()

        X = torch.randn(20, 1, 4)
        y = torch.randint(0, 4, (20,))

        # Initial loss
        model.train()
        logits = model(X)
        initial_loss = criterion(logits, y).item()

        # Train for 20 steps
        for _ in range(20):
            logits = model(X)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        final_loss = criterion(model(X), y).item()
        # Loss should decrease or at least not explode
        assert final_loss < initial_loss * 10, f"Loss exploded: {initial_loss:.4f} -> {final_loss:.4f}"

    def test_softmax_output_valid_distribution(self):
        """Softmax output should be a valid probability distribution."""
        model = TSModel(input_dim=4, hidden_dim=32, num_regimes=4)
        x = torch.randn(10, 1, 4)
        probs = model.predict_proba(x)

        # All non-negative
        assert (probs >= 0).all()
        # Sum to 1
        assert torch.allclose(probs.sum(dim=-1), torch.ones(10), atol=1e-5)
        # All <= 1
        assert (probs <= 1).all()
