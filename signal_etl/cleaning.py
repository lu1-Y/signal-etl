"""Turn a ragged raw table into a uniformly sampled analysis frame.

Spectral estimation and zero-phase IIR filtering both assume an evenly spaced
sample grid, which real acquisitions violate constantly: duplicated
timestamps, dropped packets, clock jitter, unit mismatches.  This module makes
those defects explicit and repairable, and reports exactly how much was touched
so a downstream reader can judge whether the result is trustworthy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.ndimage import median_filter

from ._util import count_runs, longest_run, odd_window
from .config import CleaningConfig
from .errors import LoadError
from .loader import LoadedFrame

# Relative deviation from the median sample interval that still counts as uniform.
MAD_TO_SIGMA = 1.4826


@dataclass
class CleanStats:
    """Audit trail for one file's cleaning pass."""

    rows_in: int = 0
    rows_out: int = 0
    channels: int = 0
    duplicate_timestamps: int = 0
    missing_values: int = 0
    filled_values: int = 0
    dropped_rows: int = 0
    outliers_repaired: int = 0
    longest_gap: int = 0
    long_gaps: int = 0
    uniform_before: bool = True
    max_jitter: float = 0.0
    resampled: bool = False
    detrended: bool = False
    sample_rate_in: float = 0.0
    sample_rate_out: float = 0.0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["warnings"] = "; ".join(self.warnings)
        return payload


@dataclass(frozen=True)
class CleanedFrame:
    """Uniformly sampled frame plus the statistics describing how it got there."""

    data: pd.DataFrame
    value_columns: Tuple[str, ...]
    sample_rate: float
    stats: CleanStats

    @property
    def n_samples(self) -> int:
        return int(len(self.data))

    @property
    def duration(self) -> float:
        if len(self.data) < 2:
            return 0.0
        return float(self.data["time"].iloc[-1] - self.data["time"].iloc[0])

    def channel(self, name: str) -> np.ndarray:
        return self.data[name].to_numpy(dtype=np.float64)


def _repair_impulses(
    values: np.ndarray, config: CleaningConfig, protect: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, int]:
    """Replace impulse spikes with a local median baseline (robust MAD test).

    ``protect`` marks samples this module synthesised itself; they are never
    treated as sensor spikes, otherwise an explicit ``missing_strategy`` such as
    ``zero`` would be silently undone by the very next cleaning step.
    """
    if config.outlier_method == "none" or values.size < 5:
        return values, 0

    span = min(odd_window(config.outlier_window, minimum=3), odd_window(values.size))
    if span < 3:
        return values, 0

    baseline = np.asarray(median_filter(values, size=span, mode="nearest"), dtype=np.float64)
    residual = values - baseline
    centred = residual - float(np.median(residual))
    spread = MAD_TO_SIGMA * float(np.median(np.abs(centred)))
    if spread <= 0.0:
        spread = float(np.std(centred))
    if spread <= 0.0:
        return values, 0

    mask = np.abs(centred) > config.outlier_threshold * spread
    if protect is not None and protect.size == mask.size:
        mask &= ~protect
    count = int(mask.sum())
    if count == 0:
        return values, 0
    repaired = values.copy()
    repaired[mask] = baseline[mask]
    return repaired, count


def _uniform_grid(times: np.ndarray, fs_out: float) -> np.ndarray:
    step = 1.0 / fs_out
    span = float(times[-1] - times[0])
    count = int(np.floor(span / step)) + 1
    return times[0] + step * np.arange(count, dtype=np.float64)


def _resample(
    frame: pd.DataFrame, value_columns: List[str], fs_in: float, fs_out: float
) -> pd.DataFrame:
    """Interpolate onto a uniform grid, anti-aliasing first when decimating."""
    times = frame["time"].to_numpy(dtype=np.float64)
    arrays = frame[value_columns].to_numpy(dtype=np.float64)

    if fs_out < 0.9 * fs_in:
        guard = 0.45 * fs_out
        sos = sps.butter(4, guard / (fs_in / 2.0), btype="low", output="sos")
        try:
            arrays = sps.sosfiltfilt(sos, arrays, axis=0)
        except ValueError:
            arrays = sps.sosfilt(sos, arrays, axis=0)

    grid = _uniform_grid(times, fs_out)
    out = {"time": grid}
    for index, column in enumerate(value_columns):
        out[column] = np.interp(grid, times, arrays[:, index])
    return pd.DataFrame(out)


def _fill_missing(
    frame: pd.DataFrame, value_columns: List[str], config: CleaningConfig, stats: CleanStats
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Fill or drop missing samples and report which positions were synthesised."""
    strategy = config.missing_strategy
    before = len(frame)
    was_missing = frame[value_columns].isna().to_numpy()

    if strategy == "drop":
        frame = frame.dropna(subset=value_columns)
        stats.dropped_rows = before - len(frame)
        dropped = frame.reset_index(drop=True)
        return dropped, np.zeros(dropped.shape[0:1] + was_missing.shape[1:], dtype=bool)

    if strategy == "zero":
        frame[value_columns] = frame[value_columns].fillna(0.0)
        stats.filled_values = stats.missing_values
        return frame, was_missing

    if strategy == "ffill":
        frame[value_columns] = frame[value_columns].ffill().bfill()
        stats.filled_values = stats.missing_values
    else:  # "interpolate": honour the time axis, not the row index
        indexed = frame.set_index("time")[value_columns]
        filled = indexed.interpolate(method="index", limit_direction="both")
        frame[value_columns] = filled.to_numpy(dtype=np.float64)
        stats.filled_values = stats.missing_values

    leftover = int(frame[value_columns].isna().sum().sum())
    if leftover:
        frame[value_columns] = frame[value_columns].fillna(0.0)
        stats.warnings.append(
            f"{leftover} value(s) could not be interpolated (all-NaN channel) and were zero-filled"
        )
    return frame, was_missing


def clean(frame: LoadedFrame, config: CleaningConfig | None = None) -> CleanedFrame:
    """Normalise one loaded frame; see :class:`CleanStats` for what is reported."""
    config = config or CleaningConfig()
    data = frame.data.copy()
    value_columns = list(frame.value_columns)
    stats = CleanStats(
        rows_in=len(data),
        channels=len(value_columns),
        sample_rate_in=frame.sample_rate,
    )
    stats.warnings.extend(frame.warnings)

    data = data.sort_values("time", kind="mergesort")
    if config.drop_duplicate_timestamps:
        duplicates = int(data.duplicated(subset="time", keep="first").sum())
        if duplicates:
            data = data.drop_duplicates(subset="time", keep="first")
            stats.duplicate_timestamps = duplicates
            stats.warnings.append(f"dropped {duplicates} duplicate timestamp(s)")
    data = data.reset_index(drop=True)

    any_missing = data[value_columns].isna().any(axis=1).to_numpy()
    stats.missing_values = int(data[value_columns].isna().sum().sum())
    stats.longest_gap = longest_run(any_missing)
    stats.long_gaps = count_runs(any_missing, int(config.max_gap_samples))
    if stats.long_gaps:
        stats.warnings.append(
            f"{stats.long_gaps} gap(s) longer than {int(config.max_gap_samples)} samples "
            f"(longest {stats.longest_gap}); interpolated values in those spans are synthetic"
        )
    synthesised = np.zeros((len(data), len(value_columns)), dtype=bool)
    if stats.missing_values:
        columns_before = list(value_columns)
        data, synthesised = _fill_missing(data, columns_before, config, stats)
        value_columns = [c for c in columns_before if c in data.columns]
        synthesised = synthesised[:, [columns_before.index(c) for c in value_columns]]

    if len(data) < 4:
        raise LoadError(f"{frame.path.name}: only {len(data)} row(s) left after cleaning")

    for index, column in enumerate(value_columns):
        repaired, count = _repair_impulses(
            data[column].to_numpy(dtype=np.float64), config, protect=synthesised[:, index]
        )
        if count:
            data[column] = repaired
            stats.outliers_repaired += count

    times = data["time"].to_numpy(dtype=np.float64)
    steps = np.diff(times)
    median_step = float(np.median(steps)) if steps.size else 0.0
    if median_step <= 0.0:
        raise LoadError(f"{frame.path.name}: non-positive median sample interval")
    fs_in = 1.0 / median_step
    stats.max_jitter = float(np.max(np.abs(steps - median_step)) / median_step) if steps.size else 0.0
    stats.uniform_before = stats.max_jitter <= config.uniformity_tolerance

    target = config.target_sample_rate
    needs_target = target is not None and not np.isclose(target, fs_in, rtol=1e-6)
    if not stats.uniform_before or needs_target:
        fs_out = float(target) if target is not None else fs_in
        data = _resample(data, value_columns, fs_in, fs_out)
        stats.resampled = True
        if not stats.uniform_before:
            stats.warnings.append(
                f"timestamps were irregular (max jitter {stats.max_jitter:.1%}); "
                f"resampled to a uniform {fs_out:g} Hz grid"
            )
    else:
        fs_out = fs_in

    if config.detrend != "none":
        arrays = data[value_columns].to_numpy(dtype=np.float64)
        data[value_columns] = sps.detrend(arrays, type=config.detrend, axis=0)
        stats.detrended = True

    stats.rows_out = len(data)
    stats.sample_rate_out = fs_out
    if stats.rows_out < 8:
        raise LoadError(f"{frame.path.name}: only {stats.rows_out} sample(s) after cleaning")

    data = data[["time", *value_columns]].astype("float64").reset_index(drop=True)
    return CleanedFrame(
        data=data,
        value_columns=tuple(value_columns),
        sample_rate=fs_out,
        stats=stats,
    )
