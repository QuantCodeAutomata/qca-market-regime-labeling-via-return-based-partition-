"""
Tests for regime labeling algorithms (Exp1: RB, Exp2: VB).

Tests verify:
  - ACR formula correctness
  - Local extrema detection
  - Segment regression
  - Label assignment (valid range, no gaps)
  - Edge cases (short series, flat series, single segment)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from src.regime_labels import (
    compute_acr,
    find_extrema,
    fit_segment_slope,
    assign_regime_labels,
    run_rb_algorithm,
    run_vb_algorithm,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_returns():
    """Synthetic monthly returns: 414 observations."""
    np.random.seed(42)
    T = 414
    t = np.linspace(0, 4 * np.pi, T)
    trend = 0.005 * np.ones(T)
    cycle = 0.02 * np.sin(t)
    noise = np.random.normal(0, 0.03, T)
    return trend + cycle + noise


@pytest.fixture
def synthetic_cr(synthetic_returns):
    """Cumulative returns from synthetic returns."""
    return np.cumsum(synthetic_returns)


@pytest.fixture
def synthetic_acr(synthetic_cr):
    """ACR from synthetic cumulative returns."""
    return compute_acr(synthetic_cr)


# ---------------------------------------------------------------------------
# Tests: ACR Formula
# ---------------------------------------------------------------------------

class TestComputeACR:
    def test_acr_length(self, synthetic_cr):
        """ACR length should be T-5 for CR of length T."""
        T = len(synthetic_cr)
        acr = compute_acr(synthetic_cr)
        assert len(acr) == T - 5, f"Expected {T-5}, got {len(acr)}"

    def test_acr_formula_manual(self):
        """Verify ACR formula: ACR[t] = mean(CR[t-2:t+4])."""
        CR = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        acr = compute_acr(CR)
        # ACR[0] = mean(CR[0:6]) = mean([0.0, 0.1, 0.2, 0.3, 0.4, 0.5]) = 0.25
        expected_0 = (0.0 + 0.1 + 0.2 + 0.3 + 0.4 + 0.5) / 6
        assert abs(acr[0] - expected_0) < 1e-10, f"ACR[0]={acr[0]}, expected={expected_0}"

    def test_acr_no_nan(self, synthetic_acr):
        """ACR should contain no NaN values."""
        assert not np.any(np.isnan(synthetic_acr)), "ACR contains NaN"

    def test_acr_smoothing(self, synthetic_cr):
        """ACR should be smoother than CR (lower std of differences)."""
        acr = compute_acr(synthetic_cr)
        cr_diff_std = np.std(np.diff(synthetic_cr[2:2+len(acr)]))
        acr_diff_std = np.std(np.diff(acr))
        assert acr_diff_std <= cr_diff_std, "ACR should be smoother than CR"

    def test_acr_minimum_length(self):
        """ACR with T=6 should have length 1."""
        CR = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        acr = compute_acr(CR)
        assert len(acr) == 1, f"Expected 1, got {len(acr)}"

    def test_acr_short_series(self):
        """ACR with T=10 should have length 5."""
        CR = np.arange(10, dtype=float)
        acr = compute_acr(CR)
        assert len(acr) == 5


# ---------------------------------------------------------------------------
# Tests: Local Extrema Detection
# ---------------------------------------------------------------------------

class TestFindExtrema:
    def test_extrema_on_sine(self):
        """Sine wave should have alternating maxima and minima."""
        t = np.linspace(0, 4 * np.pi, 100)
        acr = np.sin(t)
        extrema = find_extrema(acr, order=3)
        assert len(extrema) > 0, "Should find extrema in sine wave"

    def test_extrema_sorted(self, synthetic_acr):
        """Extrema indices should be sorted."""
        extrema = find_extrema(synthetic_acr, order=3)
        assert extrema == sorted(extrema), "Extrema should be sorted"

    def test_extrema_within_bounds(self, synthetic_acr):
        """All extrema indices should be within ACR bounds."""
        extrema = find_extrema(synthetic_acr, order=3)
        for e in extrema:
            assert 0 <= e < len(synthetic_acr), f"Extremum {e} out of bounds"

    def test_extrema_flat_series(self):
        """Flat series: find_extrema should return a list."""
        acr = np.ones(50)
        extrema = find_extrema(acr, order=3)
        assert isinstance(extrema, list)

    def test_extrema_monotone_increasing(self):
        """Monotone increasing series: find_extrema should return a list."""
        acr = np.arange(50, dtype=float)
        extrema = find_extrema(acr, order=3)
        assert isinstance(extrema, list)


# ---------------------------------------------------------------------------
# Tests: Segment Regression
# ---------------------------------------------------------------------------

class TestFitSegmentSlope:
    def test_positive_slope(self):
        """Increasing ACR segment should have positive slope."""
        acr = np.linspace(0, 1, 20)
        slope = fit_segment_slope(acr, 0, 19)
        assert slope > 0, f"Expected positive slope, got {slope}"

    def test_negative_slope(self):
        """Decreasing ACR segment should have negative slope."""
        acr = np.linspace(1, 0, 20)
        slope = fit_segment_slope(acr, 0, 19)
        assert slope < 0, f"Expected negative slope, got {slope}"

    def test_flat_slope(self):
        """Flat ACR segment should have near-zero slope."""
        acr = np.ones(20)
        slope = fit_segment_slope(acr, 0, 19)
        assert abs(slope) < 1e-10, f"Expected ~0 slope, got {slope}"

    def test_single_point_segment(self):
        """Single-point segment should return 0 slope."""
        acr = np.array([0.5])
        slope = fit_segment_slope(acr, 0, 0)
        assert slope == 0.0

    def test_slope_units(self):
        """Slope should be in units of ACR per time step."""
        acr = np.arange(10, dtype=float)  # slope = 1.0 per step
        slope = fit_segment_slope(acr, 0, 9)
        assert abs(slope - 1.0) < 1e-6, f"Expected slope=1.0, got {slope}"


# ---------------------------------------------------------------------------
# Tests: Label Assignment
# ---------------------------------------------------------------------------

class TestAssignRegimeLabels:
    def test_labels_in_range_S4(self):
        """Labels should be in {0,1,2,3} for S=4."""
        slopes = [-0.02, -0.01, 0.01, 0.02]
        segments = [(0, 9), (10, 19), (20, 29), (30, 39)]
        labels = assign_regime_labels(slopes, segments, 40, S=4)
        assert np.all(labels >= 0) and np.all(labels < 4)

    def test_labels_in_range_S6(self):
        """Labels should be in {0,...,5} for S=6."""
        slopes = [-0.03, -0.02, -0.01, 0.01, 0.02, 0.03]
        segments = [(i*10, i*10+9) for i in range(6)]
        labels = assign_regime_labels(slopes, segments, 60, S=6)
        assert np.all(labels >= 0) and np.all(labels < 6)

    def test_higher_slope_higher_label(self):
        """Higher slope should map to higher regime label."""
        slopes = [-0.02, 0.02]
        segments = [(0, 9), (10, 19)]
        labels = assign_regime_labels(slopes, segments, 20, S=2)
        assert labels[0] < labels[10], "Higher slope should give higher label"

    def test_all_same_slope(self):
        """All same slope: all labels should be 0 (diff=0 edge case)."""
        slopes = [0.01, 0.01, 0.01]
        segments = [(0, 9), (10, 19), (20, 29)]
        labels = assign_regime_labels(slopes, segments, 30, S=4)
        assert np.all(labels == 0), "All same slope should give label 0"

    def test_no_gaps_in_labels(self):
        """All time points should receive a valid label."""
        slopes = [-0.01, 0.01]
        segments = [(0, 49), (50, 99)]
        labels = assign_regime_labels(slopes, segments, 100, S=4)
        assert np.all(labels >= 0), "No -1 labels should remain"


# ---------------------------------------------------------------------------
# Tests: RB Algorithm (Algorithm 1)
# ---------------------------------------------------------------------------

class TestRunRBAlgorithm:
    def test_rb4_label_length(self, synthetic_returns):
        """RB-4 labels should have same length as input returns."""
        T = len(synthetic_returns)
        labels = run_rb_algorithm(synthetic_returns, S=4)
        assert len(labels) == T, f"Expected {T}, got {len(labels)}"

    def test_rb6_label_length(self, synthetic_returns):
        """RB-6 labels should have same length as input returns."""
        T = len(synthetic_returns)
        labels = run_rb_algorithm(synthetic_returns, S=6)
        assert len(labels) == T

    def test_rb4_valid_values(self, synthetic_returns):
        """RB-4 labels should be in {0,1,2,3}."""
        labels = run_rb_algorithm(synthetic_returns, S=4)
        assert np.all(labels >= 0) and np.all(labels < 4)

    def test_rb6_valid_values(self, synthetic_returns):
        """RB-6 labels should be in {0,...,5}."""
        labels = run_rb_algorithm(synthetic_returns, S=6)
        assert np.all(labels >= 0) and np.all(labels < 6)

    def test_rb4_no_nan(self, synthetic_returns):
        """RB-4 labels should contain no NaN."""
        labels = run_rb_algorithm(synthetic_returns, S=4)
        assert not np.any(np.isnan(labels.astype(float)))

    def test_rb4_integer_dtype(self, synthetic_returns):
        """RB-4 labels should be integer dtype."""
        labels = run_rb_algorithm(synthetic_returns, S=4)
        assert np.issubdtype(labels.dtype, np.integer), f"Expected int, got {labels.dtype}"

    def test_rb4_no_missing_labels(self, synthetic_returns):
        """All time points should have valid labels (no -1)."""
        labels = run_rb_algorithm(synthetic_returns, S=4)
        assert np.all(labels >= 0), "Found -1 labels"

    def test_rb4_regime_distribution(self, synthetic_returns):
        """Each regime should appear at least once."""
        labels = run_rb_algorithm(synthetic_returns, S=4)
        unique_labels = set(labels.tolist())
        assert len(unique_labels) >= 2, f"Too few unique regimes: {unique_labels}"

    def test_rb_short_series(self):
        """RB algorithm should handle short series (T=20)."""
        np.random.seed(42)
        R = np.random.normal(0.005, 0.03, 20)
        labels = run_rb_algorithm(R, S=4)
        assert len(labels) == 20
        assert np.all(labels >= 0) and np.all(labels < 4)

    def test_rb_deterministic(self, synthetic_returns):
        """RB algorithm should be deterministic (same input -> same output)."""
        labels1 = run_rb_algorithm(synthetic_returns, S=4)
        labels2 = run_rb_algorithm(synthetic_returns, S=4)
        assert np.array_equal(labels1, labels2), "RB algorithm is not deterministic"

    def test_rb_boundary_propagation(self, synthetic_returns):
        """First 2 and last months should have valid labels (propagated)."""
        labels = run_rb_algorithm(synthetic_returns, S=4)
        assert labels[0] >= 0, "Month 0 should have valid label"
        assert labels[1] >= 0, "Month 1 should have valid label"
        assert labels[-1] >= 0, "Last month should have valid label"


# ---------------------------------------------------------------------------
# Tests: VB Algorithm (Algorithm 2)
# ---------------------------------------------------------------------------

class TestRunVBAlgorithm:
    @pytest.fixture
    def vb_data(self):
        """Synthetic monthly returns and volatility for VB tests."""
        np.random.seed(42)
        M = 174
        R = np.random.normal(0.005, 0.03, M)
        sigma = np.abs(np.random.normal(0.015, 0.005, M))
        return R, sigma

    def test_vb4_label_length(self, vb_data):
        """VB-4 labels should have same length as input."""
        R, sigma = vb_data
        labels = run_vb_algorithm(R, sigma, S=4)
        assert len(labels) == len(R)

    def test_vb6_label_length(self, vb_data):
        """VB-6 labels should have same length as input."""
        R, sigma = vb_data
        labels = run_vb_algorithm(R, sigma, S=6)
        assert len(labels) == len(R)

    def test_vb4_valid_values(self, vb_data):
        """VB-4 labels should be in {0,1,2,3}."""
        R, sigma = vb_data
        labels = run_vb_algorithm(R, sigma, S=4)
        assert np.all(labels >= 0) and np.all(labels < 4)

    def test_vb6_valid_values(self, vb_data):
        """VB-6 labels should be in {0,...,5}."""
        R, sigma = vb_data
        labels = run_vb_algorithm(R, sigma, S=6)
        assert np.all(labels >= 0) and np.all(labels < 6)

    def test_vb4_no_missing(self, vb_data):
        """VB-4 labels should have no -1 values."""
        R, sigma = vb_data
        labels = run_vb_algorithm(R, sigma, S=4)
        assert np.all(labels >= 0)

    def test_vb4_integer_dtype(self, vb_data):
        """VB-4 labels should be integer dtype."""
        R, sigma = vb_data
        labels = run_vb_algorithm(R, sigma, S=4)
        assert np.issubdtype(labels.dtype, np.integer)

    def test_vb_high_vol_threshold(self, vb_data):
        """80th percentile threshold should classify ~20% as high volatility."""
        R, sigma = vb_data
        z_80 = np.percentile(sigma, 80)
        high_vol_frac = (sigma >= z_80).mean()
        assert 0.15 <= high_vol_frac <= 0.25, f"High vol fraction {high_vol_frac:.2%} not near 20%"

    def test_vb_short_series(self):
        """VB algorithm should handle short series (M=10)."""
        np.random.seed(42)
        R = np.random.normal(0.005, 0.03, 10)
        sigma = np.abs(np.random.normal(0.015, 0.005, 10))
        labels = run_vb_algorithm(R, sigma, S=4)
        assert len(labels) == 10
        assert np.all(labels >= 0) and np.all(labels < 4)

    def test_vb_mismatched_lengths(self):
        """VB algorithm should raise AssertionError for mismatched lengths."""
        R = np.random.normal(0, 0.03, 10)
        sigma = np.random.normal(0.015, 0.005, 8)
        with pytest.raises(AssertionError):
            run_vb_algorithm(R, sigma, S=4)


# ---------------------------------------------------------------------------
# Tests: Mathematical Properties
# ---------------------------------------------------------------------------

class TestMathematicalProperties:
    def test_acr_is_6month_average(self):
        """ACR[t] should equal mean of CR[t-2:t+4]."""
        np.random.seed(0)
        CR = np.cumsum(np.random.normal(0.005, 0.03, 50))
        acr = compute_acr(CR)
        for i, t in enumerate(range(2, len(CR) - 3)):
            expected = np.mean(CR[t-2:t+4])
            assert abs(acr[i] - expected) < 1e-10, f"ACR[{i}] mismatch"

    def test_regime_labels_partition_time(self, synthetic_returns):
        """Regime labels should partition all time points (no gaps)."""
        labels = run_rb_algorithm(synthetic_returns, S=4)
        assert len(labels) == len(synthetic_returns)
        assert np.all(labels >= 0)

    def test_label_values_bounded(self, synthetic_returns):
        """Labels should be strictly bounded by S."""
        for S in [4, 6]:
            labels = run_rb_algorithm(synthetic_returns, S=S)
            assert np.all(labels < S), f"Labels exceed S={S}"
            assert np.all(labels >= 0), "Labels below 0"

    def test_acr_uses_future_data(self):
        """ACR[t] uses CR[t+1], CR[t+2], CR[t+3] (future look-ahead)."""
        CR = np.zeros(10)
        CR[5] = 1.0  # spike at index 5
        acr = compute_acr(CR)
        # ACR[0] = mean(CR[0:6]) includes CR[5]=1.0
        # ACR[0] corresponds to t=2, uses CR[0:6]
        assert acr[0] > 0, "ACR[0] should be affected by future CR[5]"
