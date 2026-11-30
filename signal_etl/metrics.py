"""Denoising quality metrics.

Two families live here.  Reference-free estimators run on every production file
and give a rough SNR picture without needing clean data.  Reference-based
metrics are used by ``signal-etl evaluate`` against the synthetic dataset,
which ships with ground truth, so the accuracy of the estimators themselves is
measurable instead of assumed.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ._util import as_1d_float, safe_div

# Cap for a division that would otherwise produce infinity; keeps JSON/CSV valid.
MAX_SNR_DB = 120.0
DIFF_NOISE_SCALE = 1.4826 / np.sqrt(2.0)


def rms(x: np.ndarray) -> float:
    data = as_1d_float(x)
    return float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0


def power_db(x: np.ndarray) -> float:
    value = rms(x)
    if value <= 0.0:
        return -MAX_SNR_DB
    return float(20.0 * np.log10(value))


def to_db(ratio: float, floor: float = -MAX_SNR_DB) -> float:
    if not np.isfinite(ratio) or ratio <= 0.0:
        return floor
    value = float(10.0 * np.log10(ratio))
    return float(np.clip(value, floor, MAX_SNR_DB))


def estimate_noise_sigma(x: np.ndarray) -> float:
    """Robust broadband noise estimate from first differences.

    For a smoothly varying signal plus white noise, ``diff(x)`` is dominated by
    the noise, whose standard deviation is ``sqrt(2)`` times larger than the
    per-sample value.  Using the MAD instead of the standard deviation keeps
    impulse spikes from inflating the estimate.
    """
    data = as_1d_float(x)
    if data.size < 3:
        return 0.0
    deltas = np.diff(data)
    median = float(np.median(deltas))
    mad = float(np.median(np.abs(deltas - median)))
    return float(DIFF_NOISE_SCALE * mad)


def estimate_snr_db(x: np.ndarray) -> float:
    """Reference-free SNR estimate of a noisy record, in dB.

    The measured variance contains signal *and* noise, so the noise power is
    subtracted before forming the ratio; leaving it in biases the estimate high
    by exactly the noise floor.  ``signal-etl evaluate`` measures that bias
    against the synthetic ground truth instead of trusting this docstring.
    """
    data = as_1d_float(x)
    if data.size < 3:
        return 0.0
    sigma = estimate_noise_sigma(data)
    total_power = float(np.var(data))
    if sigma <= 0.0:
        return MAX_SNR_DB if total_power > 0 else 0.0
    noise_power = sigma * sigma
    signal_power = max(total_power - noise_power, 0.0)
    if signal_power <= 0.0:
        return -MAX_SNR_DB
    return to_db(safe_div(signal_power, noise_power))


def kept_to_removed_db(original: np.ndarray, denoised: np.ndarray) -> float:
    """Power of the kept signal over power of everything the chain discarded.

    This is a smoothness / aggressiveness indicator, **not** an SNR: whatever
    the filter throws away is treated as noise by definition, so it says
    nothing about whether the removed part was actually unwanted.  Use
    :func:`estimate_snr_db` on the output for a comparable before/after number.
    """
    raw = as_1d_float(original)
    clean = as_1d_float(denoised)
    if raw.size != clean.size or raw.size == 0:
        raise ValueError("original and denoised must have the same non-zero length")
    residual = raw - clean
    return to_db(safe_div(float(np.mean(np.square(clean))), float(np.mean(np.square(residual)))))


def removed_energy_db(original: np.ndarray, denoised: np.ndarray) -> float:
    """How much of the input energy the chain discarded (negative means less)."""
    raw = as_1d_float(original)
    clean = as_1d_float(denoised)
    residual_power = float(np.mean(np.square(raw - clean))) if raw.size == clean.size else 0.0
    raw_power = float(np.mean(np.square(raw)))
    return to_db(safe_div(residual_power, raw_power))


def rmse(reference: np.ndarray, estimate: np.ndarray) -> float:
    a = as_1d_float(reference)
    b = as_1d_float(estimate)
    if a.size != b.size:
        raise ValueError("rmse needs equal-length inputs")
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(a - b))))


def correlation(reference: np.ndarray, estimate: np.ndarray) -> float:
    a = as_1d_float(reference)
    b = as_1d_float(estimate)
    if a.size != b.size or a.size < 2:
        return 0.0
    if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def resample_onto(
    target_time: np.ndarray, source_time: np.ndarray, source_values: np.ndarray
) -> np.ndarray:
    """Interpolate ``source_values`` onto ``target_time`` for like-for-like scoring."""
    grid = as_1d_float(target_time)
    times = as_1d_float(source_time)
    values = as_1d_float(source_values)
    if times.size != values.size or times.size == 0:
        raise ValueError("source_time and source_values must be the same non-zero length")
    return np.interp(grid, times, values, left=values[0], right=values[-1])


def compare_with_truth(
    truth_time: np.ndarray,
    truth_values: np.ndarray,
    est_time: np.ndarray,
    est_values: np.ndarray,
    raw_values: Optional[np.ndarray] = None,
    raw_time: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Score a denoised record against the clean reference."""
    aligned = resample_onto(truth_time, est_time, est_values)
    error_after = rmse(truth_values, aligned)
    error_power = float(np.square(error_after))
    # A perfect reconstruction has zero error power; safe_div would turn that
    # into a ratio of 0 and report the *floor* instead of the ceiling.
    if error_power <= 0.0:
        true_snr_db = MAX_SNR_DB if float(np.mean(np.square(truth_values))) > 0.0 else 0.0
    else:
        true_snr_db = to_db(safe_div(float(np.mean(np.square(truth_values))), error_power))
    result: Dict[str, float] = {
        "rmse_after": error_after,
        "corr_after": correlation(truth_values, aligned),
        "true_snr_db": true_snr_db,
    }
    if raw_values is not None:
        raw_grid = raw_time if raw_time is not None else est_time
        raw_aligned = resample_onto(truth_time, raw_grid, raw_values)
        error_before = rmse(truth_values, raw_aligned)
        result["rmse_before"] = error_before
        result["corr_before"] = correlation(truth_values, raw_aligned)
        result["rmse_reduction_pct"] = (
            100.0 * (1.0 - safe_div(error_after, error_before, default=1.0))
        )
    return result
