"""
Market Regime Labeling Algorithms.

Implements:
  - Algorithm 1: Return-Based Partition (RB) — Exp1
  - Algorithm 2: Volatility-Based Partition (VB) — Exp2

Both algorithms produce integer regime labels (0 to S-1) for monthly S&P 500 data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from itertools import groupby
from scipy.signal import argrelextrema
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Algorithm 1 — Return-Based Partition (RB)
# ---------------------------------------------------------------------------

def compute_acr(CR: np.ndarray) -> np.ndarray:
    """
    Compute Averaged Cumulative Return (ACR_t).

    Formula: ACR_t = (1/6) * (CR_{t-2} + CR_{t-1} + CR_t + CR_{t+1} + CR_{t+2} + CR_{t+3})

    Valid for t in range(2, T-3) where T = len(CR).
    Uses 3-month future look-ahead — permissible for labeling only.

    Parameters
    ----------
    CR : np.ndarray
        Cumulative return array of length T.

    Returns
    -------
    np.ndarray
        ACR array of length T-5 (valid indices 2..T-4 of original series).
        ACR[0] corresponds to original index 2.
    """
    T = len(CR)
    # Valid for t in [2, T-4] inclusive → length = T-4-2+1 = T-5
    acr_vals = []
    for t in range(2, T - 3):
        val = (CR[t - 2] + CR[t - 1] + CR[t] + CR[t + 1] + CR[t + 2] + CR[t + 3]) / 6.0
        acr_vals.append(val)
    return np.array(acr_vals)


def find_extrema(ACR: np.ndarray, order: int = 3) -> List[int]:
    """
    Detect local maxima and minima of ACR using symmetric window of size order.

    A point t is a local maximum if ACR[t] >= ACR[t±k] for k in {1,2,3}.
    A point t is a local minimum if ACR[t] <= ACR[t±k] for k in {1,2,3}.

    Uses scipy.signal.argrelextrema with order=3 as the implementation.
    # Using scipy.signal.argrelextrema — Context7 confirmed

    Parameters
    ----------
    ACR : np.ndarray
        ACR array.
    order : int
        Symmetric window size. Default 3.

    Returns
    -------
    List[int]
        Sorted list of extremum indices (both maxima and minima).
    """
    maxima = argrelextrema(ACR, np.greater_equal, order=order)[0]
    minima = argrelextrema(ACR, np.less_equal, order=order)[0]
    extrema = sorted(set(maxima.tolist()) | set(minima.tolist()))
    return extrema


def fit_segment_slope(ACR: np.ndarray, b0: int, b1: int) -> float:
    """
    Fit OLS linear regression to ACR segment [b0, b1] and return slope.

    Shifts y to start at 0: y_shifted = ACR[b0:b1+1] - ACR[b0].
    # Using sklearn.linear_model.LinearRegression — Context7 confirmed

    Parameters
    ----------
    ACR : np.ndarray
        Full ACR array.
    b0 : int
        Start index (inclusive).
    b1 : int
        End index (inclusive).

    Returns
    -------
    float
        OLS slope coefficient (alpha_i).
    """
    y_seg = ACR[b0 : b1 + 1]
    y_shifted = y_seg - y_seg[0]
    x_seg = np.arange(len(y_shifted)).reshape(-1, 1)
    if len(x_seg) < 2:
        return 0.0
    reg = LinearRegression(fit_intercept=True).fit(x_seg, y_shifted)
    return float(reg.coef_[0])


def assign_regime_labels(
    slopes: List[float],
    segments: List[Tuple[int, int]],
    n_total: int,
    S: int,
) -> np.ndarray:
    """
    Assign regime labels 0..S-1 based on slope partition.

    Partition formula:
      diff = (max(slopes) - min(slopes)) / S
      label j = int((alpha - alpha_min) / diff), clamped to [0, S-1]

    Parameters
    ----------
    slopes : List[float]
        Slope for each segment.
    segments : List[Tuple[int, int]]
        (start, end) index pairs for each segment.
    n_total : int
        Total number of time points to label.
    S : int
        Number of regimes.

    Returns
    -------
    np.ndarray
        Integer label array of length n_total, dtype int32.
    """
    alpha_min = min(slopes)
    alpha_max = max(slopes)
    diff = (alpha_max - alpha_min) / S

    labels = np.full(n_total, -1, dtype=np.int32)
    for (b0, b1), alpha in zip(segments, slopes):
        if diff > 0:
            j = int((alpha - alpha_min) / diff)
        else:
            j = 0
        j = min(j, S - 1)
        labels[b0 : b1 + 1] = j

    return labels


def run_rb_algorithm(
    R: np.ndarray,
    S: int,
) -> np.ndarray:
    """
    Run Algorithm 1: Return-Based Partition to produce regime labels.

    Steps:
      1. Compute CR_t = cumsum(R)
      2. Compute ACR_t (6-month centered average of CR)
      3. Detect local extrema of ACR with order=3
      4. Fit OLS regression to each segment
      5. Assign labels 0..S-1 based on slope partition
      6. Propagate labels to boundary months (first 2, last 3)

    Parameters
    ----------
    R : np.ndarray
        Monthly simple returns, length T=414.
    S : int
        Number of regimes (4 or 6).

    Returns
    -------
    np.ndarray
        Integer label array of length T, dtype int32, values in {0,...,S-1}.
    """
    T = len(R)
    CR = np.cumsum(R)
    ACR = compute_acr(CR)  # length T-5, ACR[0] = original index 2

    extrema = find_extrema(ACR, order=3)

    # Build boundary list: [0] + extrema + [len(ACR)-1]
    boundaries = sorted(set([0] + extrema + [len(ACR) - 1]))

    # Fit regression to each segment
    slopes = []
    segments = []
    for i in range(len(boundaries) - 1):
        b0, b1 = boundaries[i], boundaries[i + 1]
        alpha = fit_segment_slope(ACR, b0, b1)
        slopes.append(alpha)
        segments.append((b0, b1))

    # Assign labels within ACR index space
    acr_labels = assign_regime_labels(slopes, segments, len(ACR), S)

    # Map ACR labels back to full monthly index
    # ACR index 0 → monthly index 2
    full_labels = np.full(T, -1, dtype=np.int32)
    acr_end_idx = 2 + len(acr_labels)  # exclusive end in full monthly index
    full_labels[2 : acr_end_idx] = acr_labels

    # Propagate: first 2 months get label of month 2
    full_labels[0] = full_labels[2]
    full_labels[1] = full_labels[2]

    # Propagate: last months (after ACR range) get label of last valid ACR month
    last_valid_idx = acr_end_idx - 1  # last month with valid ACR label
    for i in range(last_valid_idx + 1, T):
        full_labels[i] = full_labels[last_valid_idx]

    assert np.all(full_labels >= 0), "Some labels are still -1 after propagation"
    return full_labels


# ---------------------------------------------------------------------------
# Algorithm 2 — Volatility-Based Partition (VB)
# ---------------------------------------------------------------------------

def _fit_reg_with_r2(
    x_idx: np.ndarray,
    y_vals: np.ndarray,
) -> Tuple[float, float]:
    """
    Fit OLS linear regression and return (slope, R²).

    Parameters
    ----------
    x_idx : np.ndarray
        1D array of x indices.
    y_vals : np.ndarray
        1D array of y values.

    Returns
    -------
    Tuple[float, float]
        (slope, R²). Returns (0.0, 0.0) if fewer than 2 points.
    """
    if len(x_idx) < 2:
        return 0.0, 0.0
    X = x_idx.reshape(-1, 1).astype(float)
    reg = LinearRegression(fit_intercept=True).fit(X, y_vals)
    r2 = float(reg.score(X, y_vals))
    return float(reg.coef_[0]), r2


def _kmeans_best_k(
    R_seg: np.ndarray,
    random_state: int = 42,
) -> Tuple[int, np.ndarray]:
    """
    Select optimal KMeans k ∈ {2, 3} via Silhouette score.

    # Using sklearn.cluster.KMeans and sklearn.metrics.silhouette_score — Context7 confirmed

    Parameters
    ----------
    R_seg : np.ndarray
        1D array of monthly returns for the segment.
    random_state : int
        Random seed for KMeans.

    Returns
    -------
    Tuple[int, np.ndarray]
        (best_k, cluster_labels). Returns (2, None) if clustering fails.
    """
    best_k = 2
    best_labels = None
    best_sil = -1.0

    for k in [2, 3]:
        try:
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            km.fit(R_seg.reshape(-1, 1))
            if len(set(km.labels_)) < k:
                continue
            sil = silhouette_score(R_seg.reshape(-1, 1), km.labels_)
            if sil > best_sil:
                best_sil = sil
                best_k = k
                best_labels = km.labels_.copy()
        except Exception:
            pass

    return best_k, best_labels


def _process_volatility_segment(
    s_start: int,
    s_end: int,
    R_arr: np.ndarray,
    random_state: int = 42,
) -> List[Tuple[int, int, float]]:
    """
    Process one volatility-homogeneous segment via KMeans + regression decision.

    For each segment:
      1. If n_seg < 4: use single sub-segment with overall slope.
      2. Else: run KMeans (k=2,3), compare overall R² vs mean per-cluster R².
         If overall R² >= mean cluster R²: keep single segment.
         Else: split into contiguous runs by cluster label.

    Parameters
    ----------
    s_start : int
        Start index (inclusive) in the monthly array.
    s_end : int
        End index (inclusive) in the monthly array.
    R_arr : np.ndarray
        Full monthly return array.
    random_state : int
        Random seed.

    Returns
    -------
    List[Tuple[int, int, float]]
        List of (t_start, t_end, alpha) tuples.
    """
    n_seg = s_end - s_start + 1
    R_seg = R_arr[s_start : s_end + 1]
    x_seg = np.arange(n_seg, dtype=float)

    alpha_all, R1 = _fit_reg_with_r2(x_seg, R_seg)

    if n_seg < 4:
        return [(s_start, s_end, alpha_all)]

    best_k, best_labels = _kmeans_best_k(R_seg, random_state=random_state)

    if best_labels is None:
        return [(s_start, s_end, alpha_all)]

    # Per-cluster R²
    class_r2 = []
    for c in range(best_k):
        idx = np.where(best_labels == c)[0]
        if len(idx) < 2:
            class_r2.append(0.0)
            continue
        _, r2c = _fit_reg_with_r2(idx.astype(float), R_seg[idx])
        class_r2.append(r2c)
    R_opt = float(np.mean(class_r2))

    if R1 >= R_opt:
        return [(s_start, s_end, alpha_all)]

    # Split into contiguous runs by cluster label
    subsegments = []
    run_start_rel = 0
    prev_label = best_labels[0]

    for rel_i in range(1, n_seg + 1):
        at_end = rel_i == n_seg
        label_changed = (not at_end) and (best_labels[rel_i] != prev_label)

        if label_changed or at_end:
            run_end_rel = rel_i - 1
            abs_start = s_start + run_start_rel
            abs_end = s_start + run_end_rel
            run_R = R_arr[abs_start : abs_end + 1]
            run_x = np.arange(len(run_R), dtype=float)
            alpha_run, _ = _fit_reg_with_r2(run_x, run_R)
            subsegments.append((abs_start, abs_end, alpha_run))
            run_start_rel = rel_i
            if not at_end:
                prev_label = best_labels[rel_i]

    return subsegments


def run_vb_algorithm(
    R_monthly: np.ndarray,
    sigma_monthly: np.ndarray,
    S: int,
    percentile: float = 80.0,
    random_state: int = 42,
) -> np.ndarray:
    """
    Run Algorithm 2: Volatility-Based Partition to produce regime labels.

    Steps:
      1. Compute 80th percentile threshold z_80 of sigma_monthly.
      2. Classify each month as high (1) or low (0) volatility.
      3. Find transition points where high/low classification switches.
      4. For each volatility-homogeneous segment, apply KMeans + regression.
      5. Assign labels 0..S-1 based on slope partition.

    Parameters
    ----------
    R_monthly : np.ndarray
        Monthly simple returns, length M.
    sigma_monthly : np.ndarray
        Monthly volatility values, length M.
    S : int
        Number of regimes (4 or 6).
    percentile : float
        Percentile threshold for high volatility. Default 80.
    random_state : int
        Random seed for KMeans.

    Returns
    -------
    np.ndarray
        Integer label array of length M, dtype int32, values in {0,...,S-1}.
    """
    M = len(R_monthly)
    assert len(sigma_monthly) == M, "R_monthly and sigma_monthly must have same length"

    # Step 4: High/low volatility classification
    z_80 = np.percentile(sigma_monthly, percentile)
    high_vol = (sigma_monthly >= z_80).astype(int)

    # Step 5: Transition points
    transitions = [0]
    for t in range(1, M):
        if high_vol[t] != high_vol[t - 1]:
            transitions.append(t)
    transitions.append(M)

    vol_segments = [
        (transitions[i], transitions[i + 1] - 1)
        for i in range(len(transitions) - 1)
    ]

    # Step 6: Within-segment KMeans + regression
    all_subsegments: List[Tuple[int, int, float]] = []
    for s_start, s_end in vol_segments:
        subs = _process_volatility_segment(s_start, s_end, R_monthly, random_state)
        all_subsegments.extend(subs)

    # Step 8: Regime label assignment
    slopes = [s[2] for s in all_subsegments]
    segments = [(s[0], s[1]) for s in all_subsegments]

    labels = assign_regime_labels(slopes, segments, M, S)

    # Fill any remaining -1 (shouldn't happen but safety net)
    for i in range(M):
        if labels[i] == -1:
            if i > 0:
                labels[i] = labels[i - 1]
            else:
                labels[i] = 0

    assert np.all(labels >= 0), "Some VB labels are still -1"
    return labels


# ---------------------------------------------------------------------------
# Utility: build full label DataFrame
# ---------------------------------------------------------------------------

def build_label_dataframe(
    dates: pd.DatetimeIndex,
    rb4: np.ndarray,
    rb6: np.ndarray,
    vb4: np.ndarray | None = None,
    vb6: np.ndarray | None = None,
    vb_start_date: str = "2010-01-01",
) -> pd.DataFrame:
    """
    Combine all regime label arrays into a single aligned DataFrame.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Monthly date index (length T for RB labels).
    rb4 : np.ndarray
        RB-4 labels, length T.
    rb6 : np.ndarray
        RB-6 labels, length T.
    vb4 : np.ndarray, optional
        VB-4 labels, length M (starting from vb_start_date).
    vb6 : np.ndarray, optional
        VB-6 labels, length M.
    vb_start_date : str
        Start date for VB labels. Default '2010-01-01'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [RB4, RB6, VB4, VB6] (VB columns NaN before 2010).
    """
    df = pd.DataFrame({"RB4": rb4, "RB6": rb6}, index=dates)

    if vb4 is not None and vb6 is not None:
        vb_mask = dates >= vb_start_date
        vb_dates = dates[vb_mask]
        assert len(vb4) == len(vb_dates), (
            f"VB4 length {len(vb4)} != VB dates length {len(vb_dates)}"
        )
        df.loc[vb_dates, "VB4"] = vb4.astype(np.int32)
        df.loc[vb_dates, "VB6"] = vb6.astype(np.int32)

    return df
