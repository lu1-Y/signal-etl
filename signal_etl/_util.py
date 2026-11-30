"""Small numeric helpers shared across modules."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def as_1d_float(values: Any) -> np.ndarray:
    """Coerce array-like input to a contiguous 1-D ``float64`` array."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.issubdtype(array.dtype, np.floating):  # pragma: no cover - defensive
        array = array.astype(np.float64)
    return np.ascontiguousarray(array)


def odd_window(window: Any, *, minimum: int = 1) -> int:
    """Return ``window`` rounded up to the nearest odd integer >= ``minimum``.

    Symmetric filters (median, Savitzky-Golay) need an odd span so the output
    stays aligned with the input sample grid.
    """
    value = int(window)
    if value < minimum:
        value = minimum
    if value % 2 == 0:
        value += 1
    return value


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide without raising on a zero or non-finite denominator."""
    if denominator == 0.0 or not np.isfinite(denominator):
        return default
    result = numerator / denominator
    return float(result) if np.isfinite(result) else default


def longest_run(mask: Sequence[bool]) -> int:
    """Length of the longest contiguous run of ``True`` in ``mask``."""
    longest = current = 0
    for flag in mask:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def count_runs(mask: Sequence[bool], min_length: int) -> int:
    """Count contiguous ``True`` runs whose length is >= ``min_length``."""
    runs = length = 0
    for flag in list(mask) + [False]:
        if flag:
            length += 1
        elif length:
            runs += int(length >= min_length)
            length = 0
    return runs
