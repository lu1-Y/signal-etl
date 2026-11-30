"""Denoising filters, registered by name so a config file can drive the chain.

Every filter has the signature ``f(x, fs, **params) -> y`` and must preserve
both the sample count and the sample grid, which is what lets stages be
composed in any order and compared stage by stage.  IIR stages use zero-phase
forward-backward filtering so that peaks are not shifted in time, with an
automatic causal fallback for records too short to pad.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.ndimage import gaussian_filter1d, median_filter

from ._util import as_1d_float, odd_window
from .errors import FilterError

FilterFunc = Callable[..., np.ndarray]
FILTERS: Dict[str, FilterFunc] = {}
MAX_BUTTERWORTH_ORDER = 10


def register(name: str) -> Callable[[FilterFunc], FilterFunc]:
    """Decorator that publishes a filter under ``name``."""

    def decorator(func: FilterFunc) -> FilterFunc:
        if name in FILTERS:
            raise FilterError(f"filter {name!r} is already registered")
        FILTERS[name] = func
        return func

    return decorator


def available_filters() -> Tuple[str, ...]:
    return tuple(sorted(FILTERS))


@dataclass(frozen=True)
class StageResult:
    """What one filter stage did, used for the per-stage diagnostic table."""

    name: str
    rms_in: float
    rms_out: float
    residual_rms: float
    removed_db: float


@dataclass(frozen=True)
class FilterTrace:
    output: np.ndarray
    stages: Tuple[StageResult, ...]


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _check_fs(fs: Any) -> float:
    value = float(fs)
    if not np.isfinite(value) or value <= 0.0:
        raise FilterError(f"sample rate must be finite and positive, got {fs!r}")
    return value


def _check_band(low: float, high: float, fs: float) -> Tuple[float, float]:
    nyquist = fs / 2.0
    if not (0.0 < low < high < nyquist):
        raise FilterError(
            f"band [{low:g}, {high:g}] Hz must satisfy 0 < low < high < {nyquist:g} Hz (fs={fs:g})"
        )
    return low, high


def _check_cutoff(cutoff: float, fs: float, label: str = "cutoff") -> float:
    nyquist = fs / 2.0
    if not np.isfinite(cutoff) or not 0.0 < cutoff < nyquist:
        raise FilterError(
            f"{label}={cutoff:g} Hz is outside the usable range (0, {nyquist:g}) Hz for fs={fs:g} Hz"
        )
    return cutoff


def _check_order(order: Any) -> int:
    value = int(order)
    if not 1 <= value <= MAX_BUTTERWORTH_ORDER:
        raise FilterError(f"order must be within 1..{MAX_BUTTERWORTH_ORDER}, got {order!r}")
    return value


def _fit_odd(window: Any, n: int, *, minimum: int = 3) -> int:
    """Largest usable odd window for a signal of length ``n``."""
    limit = n if n % 2 == 1 else n - 1
    value = min(odd_window(window, minimum=minimum), limit)
    return max(value, 1)


def _zero_phase_sos(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    try:
        return sps.sosfiltfilt(sos, x)
    except ValueError:
        return sps.sosfilt(sos, x)


def _zero_phase_tf(x: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    try:
        return sps.filtfilt(b, a, x)
    except ValueError:
        return sps.lfilter(b, a, x)


@register("moving_average")
def moving_average(x: np.ndarray, fs: float, window: int = 5) -> np.ndarray:
    """Boxcar mean with reflected edges, so endpoints are not pulled to zero."""
    _check_fs(fs)
    data = as_1d_float(x)
    if data.size < 3:
        return data.copy()
    half = min(odd_window(window, minimum=1) // 2, data.size - 1)
    if half == 0:
        return data.copy()
    span = 2 * half + 1
    padded = np.pad(data, half, mode="reflect")
    kernel = np.full(span, 1.0 / span)
    return np.convolve(padded, kernel, mode="valid")


@register("median")
def median(x: np.ndarray, fs: float, window: int = 5) -> np.ndarray:
    """Rank filter that removes impulse noise without blurring step edges."""
    _check_fs(fs)
    data = as_1d_float(x)
    span = _fit_odd(window, data.size)
    if data.size < 3 or span < 3:
        return data.copy()
    return np.asarray(median_filter(data, size=span, mode="nearest"), dtype=np.float64)


@register("savgol")
def savgol(x: np.ndarray, fs: float, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Local polynomial fit: smooths noise while preserving peak height."""
    _check_fs(fs)
    data = as_1d_float(x)
    degree = int(polyorder)
    if degree < 0:
        raise FilterError(f"polyorder must be >= 0, got {polyorder!r}")
    span = _fit_odd(window, data.size, minimum=degree + 2)
    if span < 3 or span <= degree:
        return data.copy()
    return np.asarray(sps.savgol_filter(data, span, degree), dtype=np.float64)


@register("gaussian")
def gaussian(x: np.ndarray, fs: float, sigma: float = 2.0) -> np.ndarray:
    """Gaussian smoothing with ``sigma`` expressed in samples."""
    _check_fs(fs)
    value = float(sigma)
    if not np.isfinite(value) or value <= 0.0:
        raise FilterError(f"sigma must be positive, got {sigma!r}")
    data = as_1d_float(x)
    if data.size < 3:
        return data.copy()
    return np.asarray(gaussian_filter1d(data, value, mode="nearest"), dtype=np.float64)


@register("ewm")
def ewm(x: np.ndarray, fs: float, alpha: float = 0.2) -> np.ndarray:
    """Exponentially weighted mean, the causal one-pass streaming option."""
    _check_fs(fs)
    value = float(alpha)
    if not 0.0 < value <= 1.0:
        raise FilterError(f"alpha must be within (0, 1], got {alpha!r}")
    data = as_1d_float(x)
    series = pd.Series(data).ewm(alpha=value, adjust=False).mean()
    return series.to_numpy(dtype=np.float64)


@register("butter_lowpass")
def butter_lowpass(x: np.ndarray, fs: float, cutoff: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth low-pass, the main broadband noise remover."""
    rate = _check_fs(fs)
    _check_cutoff(float(cutoff), rate)
    degree = _check_order(order)
    sos = sps.butter(degree, float(cutoff) / (rate / 2.0), btype="low", output="sos")
    return _zero_phase_sos(as_1d_float(x), sos)


@register("butter_highpass")
def butter_highpass(x: np.ndarray, fs: float, cutoff: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth high-pass, used to drop drift and baseline wander."""
    rate = _check_fs(fs)
    _check_cutoff(float(cutoff), rate, "cutoff")
    degree = _check_order(order)
    sos = sps.butter(degree, float(cutoff) / (rate / 2.0), btype="high", output="sos")
    return _zero_phase_sos(as_1d_float(x), sos)


@register("butter_bandpass")
def butter_bandpass(
    x: np.ndarray, fs: float, low: float, high: float, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth band-pass for keeping one band of interest."""
    rate = _check_fs(fs)
    low_hz, high_hz = _check_band(float(low), float(high), rate)
    degree = _check_order(order)
    sos = sps.butter(degree, [low_hz, high_hz] , btype="bandpass", fs=rate, output="sos")
    return _zero_phase_sos(as_1d_float(x), sos)


@register("butter_bandstop")
def butter_bandstop(
    x: np.ndarray, fs: float, low: float, high: float, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth band-stop for a wide interference band."""
    rate = _check_fs(fs)
    low_hz, high_hz = _check_band(float(low), float(high), rate)
    degree = _check_order(order)
    sos = sps.butter(degree, [low_hz, high_hz], btype="bandstop", fs=rate, output="sos")
    return _zero_phase_sos(as_1d_float(x), sos)


@register("notch")
def notch(x: np.ndarray, fs: float, freq: float, q: float = 30.0) -> np.ndarray:
    """Narrow IIR notch, typically aimed at 50/60 Hz mains pickup."""
    rate = _check_fs(fs)
    _check_cutoff(float(freq), rate, "freq")
    quality = float(q)
    if not np.isfinite(quality) or quality <= 0.0:
        raise FilterError(f"q must be positive, got {q!r}")
    b, a = sps.iirnotch(float(freq) / (rate / 2.0), quality)
    return _zero_phase_tf(as_1d_float(x), b, a)


def apply_chain(
    x: Sequence[float] | np.ndarray,
    fs: float,
    specs: Sequence[Any],
    *,
    trace: bool = False,
) -> FilterTrace:
    """Run ``specs`` in order and optionally record what each stage removed."""
    data = as_1d_float(x)
    if data.size == 0:
        raise FilterError("cannot filter an empty signal")
    if not np.isfinite(data).any():
        raise FilterError("input signal contains no finite samples")
    if not specs:
        raise FilterError("filter chain is empty")

    current = data
    stages: List[StageResult] = []
    for spec in specs:
        func = FILTERS.get(spec.name)
        if func is None:
            raise FilterError(
                f"unknown filter {spec.name!r}; available: {list(available_filters())}"
            )
        try:
            produced = as_1d_float(func(current, fs, **spec.params))
        except FilterError:
            raise
        except (TypeError, ValueError) as exc:
            raise FilterError(f"filter {spec.name!r} failed with params {dict(spec.params)}: {exc}") from exc

        if produced.size != current.size:
            raise FilterError(
                f"filter {spec.name!r} changed the sample count "
                f"({current.size} -> {produced.size})"
            )
        if not np.isfinite(produced).all():
            raise FilterError(f"filter {spec.name!r} produced non-finite output (it may be unstable)")

        if trace:
            rms_in = _rms(current)
            rms_out = _rms(produced)
            residual = _rms(current - produced)
            removed = 20.0 * np.log10(residual / rms_in) if rms_in > 0 and residual > 0 else 0.0
            stages.append(
                StageResult(
                    name=spec.name,
                    rms_in=rms_in,
                    rms_out=rms_out,
                    residual_rms=residual,
                    removed_db=float(removed),
                )
            )
        current = produced

    return FilterTrace(output=current, stages=tuple(stages))
