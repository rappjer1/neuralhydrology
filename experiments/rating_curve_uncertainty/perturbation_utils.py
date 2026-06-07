from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


EPS = 1.0e-6
DEFAULT_THRESHOLD_QUANTILES = (0.50, 0.80, 0.90, 0.95, 0.99)


def quantile_key(quantile: float) -> str:
    return f"q{int(round(float(quantile) * 100)):02d}"


def _finite(values: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def _safe_mean(values: Sequence[float] | np.ndarray) -> float:
    finite = _finite(values)
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))


def _safe_median(values: Sequence[float] | np.ndarray) -> float:
    finite = _finite(values)
    if finite.size == 0:
        return math.nan
    return float(np.median(finite))


def _safe_percentile(values: Sequence[float] | np.ndarray, percentile: float) -> float:
    finite = _finite(values)
    if finite.size == 0:
        return math.nan
    return float(np.percentile(finite, percentile))


def compute_basin_thresholds(
    observed_by_basin: Mapping[str, Sequence[float] | np.ndarray],
    quantiles: Sequence[float] = DEFAULT_THRESHOLD_QUANTILES,
) -> dict[str, dict[str, float]]:
    """Compute per-basin flow thresholds from training-period observations."""
    thresholds: dict[str, dict[str, float]] = {}
    for basin_id, observed in observed_by_basin.items():
        finite = _finite(observed)
        row: dict[str, float] = {"sample_count": float(finite.size)}
        if finite.size == 0:
            for quantile in quantiles:
                row[quantile_key(quantile)] = math.nan
        else:
            for quantile in quantiles:
                row[quantile_key(quantile)] = float(np.quantile(finite, float(quantile)))
        thresholds[str(basin_id)] = row
    return thresholds


def compute_tail_weight(
    observed: Sequence[float] | np.ndarray,
    low_threshold: float,
    high_threshold: float,
) -> np.ndarray:
    """Return a smooth 0..1 high-flow weight from low_threshold to high_threshold."""
    q = np.asarray(observed, dtype=np.float64)
    weight = np.zeros(q.shape, dtype=np.float64)
    valid = np.isfinite(q)
    if not (math.isfinite(low_threshold) and math.isfinite(high_threshold)):
        return weight
    if high_threshold <= low_threshold:
        weight[valid & (q >= high_threshold)] = 1.0
        return weight

    transition = valid & (q > low_threshold) & (q < high_threshold)
    t = (q[transition] - low_threshold) / (high_threshold - low_threshold)
    weight[transition] = t * t * (3.0 - 2.0 * t)
    weight[valid & (q >= high_threshold)] = 1.0
    return weight


def apply_deterministic_tail_perturbation(
    observed: Sequence[float] | np.ndarray,
    thresholds: Mapping[str, float],
    delta: float,
    activation_quantile: float = 0.80,
    saturation_quantile: float = 0.99,
    eps: float = EPS,
    preserve_zeros: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a deterministic multiplicative tail perturbation in log space."""
    original = np.asarray(observed, dtype=np.float64)
    low = float(thresholds.get(quantile_key(activation_quantile), math.nan))
    high = float(thresholds.get(quantile_key(saturation_quantile), math.nan))
    weight = compute_tail_weight(original, low, high)
    perturbed = (original + eps) * np.exp(float(delta) * weight) - eps
    perturbed = np.maximum(perturbed, 0.0)
    perturbed[~np.isfinite(original)] = np.nan
    if preserve_zeros:
        perturbed[np.isfinite(original) & (original == 0.0)] = 0.0
    return perturbed, weight


def identify_high_flow_events(
    observed: Sequence[float] | np.ndarray,
    threshold: float,
    min_event_gap: int = 1,
    min_event_length: int = 1,
) -> list[np.ndarray]:
    """Identify event-coherent high-flow periods above a threshold."""
    q = np.asarray(observed, dtype=np.float64).reshape(-1)
    if not math.isfinite(threshold):
        return []
    positions = np.where(np.isfinite(q) & (q >= threshold))[0]
    if positions.size == 0:
        return []

    events: list[np.ndarray] = []
    current = [int(positions[0])]
    previous = int(positions[0])
    for position_value in positions[1:]:
        position = int(position_value)
        if position - previous <= min_event_gap:
            current.append(position)
        else:
            if len(current) >= min_event_length:
                events.append(np.asarray(current, dtype=np.int64))
            current = [position]
        previous = position

    if len(current) >= min_event_length:
        events.append(np.asarray(current, dtype=np.int64))
    return events


def apply_event_coherent_stochastic_perturbation(
    observed: Sequence[float] | np.ndarray,
    thresholds: Mapping[str, float],
    rng: np.random.Generator,
    basin_bias_std: float,
    event_noise_std: float,
    activation_quantile: float = 0.80,
    saturation_quantile: float = 0.99,
    event_threshold_quantile: float = 0.95,
    eps: float = EPS,
    min_event_gap: int = 1,
    min_event_length: int = 1,
    preserve_zeros: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply basin-level bias plus one random log-space perturbation per event."""
    original = np.asarray(observed, dtype=np.float64)
    low = float(thresholds.get(quantile_key(activation_quantile), math.nan))
    high = float(thresholds.get(quantile_key(saturation_quantile), math.nan))
    event_threshold = float(thresholds.get(quantile_key(event_threshold_quantile), math.nan))

    weight = compute_tail_weight(original, low, high)
    basin_bias = float(rng.normal(0.0, float(basin_bias_std)))
    delta_by_day = np.full(original.shape, basin_bias, dtype=np.float64)
    events = identify_high_flow_events(original, event_threshold, min_event_gap, min_event_length)
    event_deltas = []
    for event_id, positions in enumerate(events, start=1):
        event_delta = float(rng.normal(0.0, float(event_noise_std)))
        delta_by_day[positions] = basin_bias + event_delta
        event_deltas.append({"event_index": event_id, "event_delta": event_delta, "event_length": int(positions.size)})

    perturbed = (original + eps) * np.exp(delta_by_day * weight) - eps
    perturbed = np.maximum(perturbed, 0.0)
    perturbed[~np.isfinite(original)] = np.nan
    if preserve_zeros:
        perturbed[np.isfinite(original) & (original == 0.0)] = 0.0

    metadata = {
        "basin_bias": basin_bias,
        "event_count": len(events),
        "event_threshold": event_threshold,
        "event_deltas": event_deltas,
    }
    return perturbed, weight, delta_by_day, metadata


def summarize_perturbation(
    original: Sequence[float] | np.ndarray,
    perturbed: Sequence[float] | np.ndarray,
    basin_id: str,
    scenario: str,
    realization: int,
    period: str = "",
    dates: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize how a perturbation changed a basin target series."""
    original_array = np.asarray(original, dtype=np.float64).reshape(-1)
    perturbed_array = np.asarray(perturbed, dtype=np.float64).reshape(-1)
    valid = np.isfinite(original_array) & np.isfinite(perturbed_array)
    changed = valid & (np.abs(perturbed_array - original_array) > 1.0e-12)
    row: dict[str, Any] = {
        "period": period,
        "scenario": scenario,
        "realization": realization,
        "basin_id": str(basin_id),
        "sample_count": int(np.sum(valid)),
        "changed_count": int(np.sum(changed)),
        "changed_fraction": float(np.mean(changed[valid])) if np.any(valid) else math.nan,
        "mean_abs_change": _safe_mean(np.abs(perturbed_array[valid] - original_array[valid])),
        "median_abs_change": _safe_median(np.abs(perturbed_array[valid] - original_array[valid])),
    }

    for percentile in (50, 80, 90, 95, 99, 100):
        original_value = _safe_percentile(original_array[valid], percentile)
        perturbed_value = _safe_percentile(perturbed_array[valid], percentile)
        prefix = "max" if percentile == 100 else f"p{percentile:02d}"
        row[f"original_{prefix}"] = original_value
        row[f"perturbed_{prefix}"] = perturbed_value
        if math.isfinite(original_value) and abs(original_value) > EPS:
            row[f"{prefix}_ratio"] = perturbed_value / original_value
        else:
            row[f"{prefix}_ratio"] = math.nan
        row[f"{prefix}_abs_change"] = perturbed_value - original_value

    if dates is not None and np.any(valid):
        years = pd.to_datetime(np.asarray(dates).reshape(-1)[valid]).year
        annual = pd.DataFrame({
            "year": years,
            "original": original_array[valid],
            "perturbed": perturbed_array[valid],
        }).groupby("year", as_index=False).max(numeric_only=True)
        if not annual.empty:
            denom = annual["original"].to_numpy(dtype=np.float64)
            numer = annual["perturbed"].to_numpy(dtype=np.float64)
            annual_valid = np.isfinite(denom) & np.isfinite(numer) & (np.abs(denom) > EPS)
            row["annual_max_count"] = int(np.sum(annual_valid))
            row["annual_max_ratio_mean"] = _safe_mean(numer[annual_valid] / denom[annual_valid])
            row["annual_max_abs_change_mean"] = _safe_mean(numer[annual_valid] - denom[annual_valid])
        else:
            row["annual_max_count"] = 0
            row["annual_max_ratio_mean"] = math.nan
            row["annual_max_abs_change_mean"] = math.nan
    return row
