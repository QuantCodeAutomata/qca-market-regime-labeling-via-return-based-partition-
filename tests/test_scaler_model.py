"""
Tests for Scaler model (Exp6) and combined TS+NLP evaluation.

Tests verify:
  - Scaler architecture and weight properties
  - Combined prediction validity
  - Improvement ratio computation
  - Edge cases
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import pytest
from src.scaler_model import (
    ScalerModel,
    ScalerDataset,
    evaluate_combined_model,
    compute_improvement_ratios,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def scaler_S4():
    """ScalerModel for S=4."""
    return ScalerModel(S=4)


@pytest.fixture
def scaler_S6():
    """ScalerModel for S=6."""
    return ScalerModel(S=6)


@pytest.fixture
def sample_P1_P2_S4():
    """Sample P1 and P2 arrays for S=4."""
    np.random.seed(42)
    N = 20
    # Generate valid probability distributions
    P1 = np.random.dirichlet(np.ones(4), N).astype(np.float32)
    P2 = np.random.dirichlet(np.ones(4), N).astype(np.float32)
    y = np.random.randint(0, 4, N)
    return P1, P2, y


# ---------------------------------------------------------------------------
# Tests: Scaler Architecture
# ---------------------------------------------------------------------------

class TestScalerModelArchitecture:
    def test_output_shape_S4(self, scaler_S4):
        """Scaler output should be (batch, 2) for S=4."""
        x = torch.randn(8, 8)  # 2*S=8
        weights = scaler_S4(x)
        assert weights.shape == (8, 2), f"Expected (8,2), got {weights.shape}"

    def test_output_shape_S6(self, scaler_S6):
        """Scaler output should be (batch, 2) for S=6."""
        x = torch.randn(8, 12)  # 2*S=12
        weights = scaler_S6(x)
        assert weights.shape == (8, 2), f"Expected (8,2), got {weights.shape}"

    def test_weights_sum_to_one(self, scaler_S4):
        """Scaler weights should sum to 1 per sample (softmax output)."""
        x = torch.randn(10, 8)
        weights = scaler_S4(x)
        row_sums = weights.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones(10), atol=1e-5), \
            f"Weights don't sum to 1: {row_sums}"

    def test_weights_non_negative(self, scaler_S4):
        """Scaler weights should be non-negative (softmax output)."""
        x = torch.randn(10, 8)
        weights = scaler_S4(x)
        assert (weights >= 0).all(), "Found negative weights"

    def test_weights_bounded(self, scaler_S4):
        """Scaler weights should be in [0, 1]."""
        x = torch.randn(10, 8)
        weights = scaler_S4(x)
        assert (weights <= 1).all(), "Found weights > 1"

    def test_parameter_count_reasonable(self):
        """Scaler should have reasonable parameter count."""
        model = ScalerModel(S=4)
        n_params = model.count_parameters()
        assert n_params > 1000, f"Too few parameters: {n_params}"
        print(f"  ScalerModel S=4 parameters: {n_params:,}")

    def test_gradient_flow(self, scaler_S4):
        """Gradients should flow through the scaler."""
        x = torch.randn(4, 8, requires_grad=False)
        weights = scaler_S4(x)
        loss = weights.sum()
        loss.backward()
        for name, param in scaler_S4.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# Tests: ScalerDataset
# ---------------------------------------------------------------------------

class TestScalerDataset:
    def test_dataset_length(self, sample_P1_P2_S4):
        """Dataset length should match input length."""
        P1, P2, y = sample_P1_P2_S4
        ds = ScalerDataset(P1, P2, y)
        assert len(ds) == len(y)

    def test_dataset_item_shapes(self, sample_P1_P2_S4):
        """Dataset items should have correct shapes."""
        P1, P2, y = sample_P1_P2_S4
        ds = ScalerDataset(P1, P2, y)
        x, p1, p2, label = ds[0]
        assert x.shape == (8,), f"Expected (8,), got {x.shape}"  # 2*S=8
        assert p1.shape == (4,), f"Expected (4,), got {p1.shape}"
        assert p2.shape == (4,), f"Expected (4,), got {p2.shape}"
        assert label.shape == (), "Label should be scalar"

    def test_dataset_concatenation(self, sample_P1_P2_S4):
        """Dataset x should be concatenation of P1 and P2."""
        P1, P2, y = sample_P1_P2_S4
        ds = ScalerDataset(P1, P2, y)
        x, p1, p2, _ = ds[0]
        expected_x = torch.cat([p1, p2])
        assert torch.allclose(x, expected_x), "x should be concat of P1 and P2"


# ---------------------------------------------------------------------------
# Tests: Combined Prediction
# ---------------------------------------------------------------------------

class TestCombinedPrediction:
    def test_combined_probs_sum_to_one(self, sample_P1_P2_S4, scaler_S4):
        """Combined probabilities should sum to 1."""
        P1, P2, y = sample_P1_P2_S4
        result = evaluate_combined_model(P1, P2, y, scaler_S4)
        P_combined = result["P_combined"]
        row_sums = P_combined.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-5), f"Combined probs don't sum to 1: {row_sums}"

    def test_combined_probs_non_negative(self, sample_P1_P2_S4, scaler_S4):
        """Combined probabilities should be non-negative."""
        P1, P2, y = sample_P1_P2_S4
        result = evaluate_combined_model(P1, P2, y, scaler_S4)
        assert np.all(result["P_combined"] >= 0), "Found negative combined probabilities"

    def test_combined_probs_shape(self, sample_P1_P2_S4, scaler_S4):
        """Combined probabilities should have shape (N, S)."""
        P1, P2, y = sample_P1_P2_S4
        result = evaluate_combined_model(P1, P2, y, scaler_S4)
        assert result["P_combined"].shape == (len(y), 4), \
            f"Expected ({len(y)},4), got {result['P_combined'].shape}"

    def test_pred_labels_valid_range(self, sample_P1_P2_S4, scaler_S4):
        """Predicted labels should be in {0,...,S-1}."""
        P1, P2, y = sample_P1_P2_S4
        result = evaluate_combined_model(P1, P2, y, scaler_S4)
        pred = result["pred_labels"]
        assert np.all(pred >= 0) and np.all(pred < 4), f"Invalid pred labels: {set(pred.tolist())}"

    def test_accuracy_in_range(self, sample_P1_P2_S4, scaler_S4):
        """Accuracy should be in [0, 1]."""
        P1, P2, y = sample_P1_P2_S4
        result = evaluate_combined_model(P1, P2, y, scaler_S4)
        assert 0.0 <= result["acc"] <= 1.0, f"Accuracy {result['acc']} out of range"

    def test_wF1_in_range(self, sample_P1_P2_S4, scaler_S4):
        """Weighted F1 should be in [0, 1]."""
        P1, P2, y = sample_P1_P2_S4
        result = evaluate_combined_model(P1, P2, y, scaler_S4)
        assert 0.0 <= result["wF1"] <= 1.0, f"wF1 {result['wF1']} out of range"

    def test_weights_shape(self, sample_P1_P2_S4, scaler_S4):
        """Scaler weights should have shape (N, 2)."""
        P1, P2, y = sample_P1_P2_S4
        result = evaluate_combined_model(P1, P2, y, scaler_S4)
        assert result["weights"].shape == (len(y), 2), \
            f"Expected ({len(y)},2), got {result['weights'].shape}"


# ---------------------------------------------------------------------------
# Tests: Improvement Ratios
# ---------------------------------------------------------------------------

class TestImprovementRatios:
    def test_positive_improvement(self):
        """Positive improvement should give positive uplift."""
        result = compute_improvement_ratios(
            ts_acc=0.55, ts_wF1=0.39,
            combined_acc=0.81, combined_wF1=0.82,
        )
        assert result["acc_uplift_pct"] > 0, "Expected positive accuracy uplift"
        assert result["wF1_uplift_pct"] > 0, "Expected positive wF1 uplift"

    def test_no_improvement(self):
        """No improvement should give zero uplift."""
        result = compute_improvement_ratios(
            ts_acc=0.55, ts_wF1=0.39,
            combined_acc=0.55, combined_wF1=0.39,
        )
        assert abs(result["acc_uplift_pct"]) < 1e-6
        assert abs(result["wF1_uplift_pct"]) < 1e-6

    def test_paper_vb6_improvement(self):
        """VB-6 improvement should be ~73% for accuracy."""
        result = compute_improvement_ratios(
            ts_acc=0.37, ts_wF1=0.36,
            combined_acc=0.64, combined_wF1=0.66,
        )
        expected_acc_uplift = (0.64 - 0.37) / 0.37 * 100
        assert abs(result["acc_uplift_pct"] - expected_acc_uplift) < 0.1

    def test_paper_rb4_wf1_improvement(self):
        """RB-4 wF1 improvement should be ~110%."""
        result = compute_improvement_ratios(
            ts_acc=0.55, ts_wF1=0.39,
            combined_acc=0.81, combined_wF1=0.82,
        )
        expected_wf1_uplift = (0.82 - 0.39) / 0.39 * 100
        assert abs(result["wF1_uplift_pct"] - expected_wf1_uplift) < 0.1

    def test_negative_improvement(self):
        """Negative improvement should give negative uplift."""
        result = compute_improvement_ratios(
            ts_acc=0.80, ts_wF1=0.75,
            combined_acc=0.60, combined_wF1=0.55,
        )
        assert result["acc_uplift_pct"] < 0
        assert result["wF1_uplift_pct"] < 0

    def test_zero_ts_baseline(self):
        """Zero TS baseline should not cause division by zero."""
        result = compute_improvement_ratios(
            ts_acc=0.0, ts_wF1=0.0,
            combined_acc=0.5, combined_wF1=0.5,
        )
        assert np.isfinite(result["acc_uplift_pct"])
        assert np.isfinite(result["wF1_uplift_pct"])


# ---------------------------------------------------------------------------
# Tests: Training Properties
# ---------------------------------------------------------------------------

class TestScalerTraining:
    def test_scaler_trainable(self):
        """Scaler should be trainable with Adagrad."""
        model = ScalerModel(S=4)
        from torch.optim import Adagrad
        optimizer = Adagrad(model.parameters(), lr=5e-3, weight_decay=1e-2)
        assert optimizer is not None

    def test_scaler_loss_computable(self, sample_P1_P2_S4):
        """NLLLoss should be computable on scaler output."""
        P1, P2, y = sample_P1_P2_S4
        model = ScalerModel(S=4)
        criterion = torch.nn.NLLLoss()

        P1_t = torch.FloatTensor(P1)
        P2_t = torch.FloatTensor(P2)
        y_t = torch.LongTensor(y)
        x = torch.cat([P1_t, P2_t], dim=-1)

        weights = model(x)
        w1 = weights[:, 0:1]
        w2 = weights[:, 1:2]
        P_combined = w1 * P1_t + w2 * P2_t
        P_combined = P_combined / (P_combined.sum(dim=-1, keepdim=True) + 1e-8)

        log_P = torch.log(P_combined + 1e-8)
        loss = criterion(log_P, y_t)
        assert loss.item() > 0
        assert not torch.isnan(loss)

    def test_combined_prediction_convex_combination(self, sample_P1_P2_S4):
        """Combined prediction should be a convex combination of P1 and P2."""
        P1, P2, y = sample_P1_P2_S4
        model = ScalerModel(S=4)
        model.eval()

        P1_t = torch.FloatTensor(P1)
        P2_t = torch.FloatTensor(P2)
        x = torch.cat([P1_t, P2_t], dim=-1)

        with torch.no_grad():
            weights = model(x)
            w1 = weights[:, 0:1]
            w2 = weights[:, 1:2]
            P_combined = w1 * P1_t + w2 * P2_t
            P_combined = P_combined / (P_combined.sum(dim=-1, keepdim=True) + 1e-8)

        # Combined should be valid probability distribution
        assert torch.allclose(P_combined.sum(dim=-1), torch.ones(len(y)), atol=1e-4)
        assert (P_combined >= 0).all()
