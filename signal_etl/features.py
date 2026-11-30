"""Time- and frequency-domain descriptors computed per channel.

Features are returned as a flat ``dict[str, float]`` so that a batch of files
becomes a single tidy :class:`pandas.DataFrame` without any bespoke glue, and
so the manifest can be loaded straight into a spreadsheet or a notebook.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as sps
from scipy import stats as spstats

from ._util import as_1d_float, safe_div
from .config import FeatureConfig

MIN_WELCH_SAMPLES = 16


def _moment(value: float) -> float:
    """Return ``value`` unless it is not finite, in which case return 0.0.

    A flatlined channel has zero variance, so the unbiased moment estimators
    divide by zero and produce NaN.  Keeping NaN would poison the tidy tables,
    so it is reported as 0.0 -- the same "no shape information" answer used for
    records too short to have a shape.
    """
    return float(value) if np.isfinite(value) else 0.0


def rms(x: np.ndarray) -> float:
    data = as_1d_float(x)
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data))))


def time_domain_features(x: np.ndarray) -> Dict[str, float]:
    """Amplitude and shape statistics that need no sampling-rate assumption."""
    data = as_1d_float(x)
    if data.size == 0:
        return {}
    value_rms = rms(data)
    peak = float(np.max(np.abs(data)))
    centred = data - float(np.mean(data))
    crossings = int(np.count_nonzero(np.diff(np.signbit(centred))))
    duration_scale = float(data.size)
    with warnings.catch_warnings():
        # scipy warns about catastrophic cancellation on near-constant input;
        # that case is handled by _moment instead of surfacing in a batch log.
        warnings.simplefilter("ignore", RuntimeWarning)
        skew = _moment(float(spstats.skew(data, bias=False))) if data.size > 2 else 0.0
        kurtosis = (
            _moment(float(spstats.kurtosis(data, bias=False))) if data.size > 3 else 0.0
        )
    return {
        "n_samples": float(data.size),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "rms": value_rms,
        "peak": peak,
        "peak_to_peak": float(np.ptp(data)),
        "crest_factor": safe_div(peak, value_rms),
        "skew": skew,
        "kurtosis": kurtosis,
        "zero_crossing_rate": safe_div(float(crossings), duration_scale),
    }


def power_spectrum(
    x: np.ndarray, fs: float, config: Optional[FeatureConfig] = None
) -> Optional[tuple]:
    """Welch PSD estimate, or ``None`` when the record is too short."""
    config = config or FeatureConfig()
    data = as_1d_float(x)
    if data.size < MIN_WELCH_SAMPLES or fs <= 0:
        return None
    segment = int(min(max(config.welch_segments, MIN_WELCH_SAMPLES), data.size))
    freqs, psd = sps.welch(data, fs=float(fs), nperseg=segment, detrend="constant")
    return freqs, psd


def spectral_features(
    x: np.ndarray, fs: float, config: Optional[FeatureConfig] = None
) -> Dict[str, float]:
    """Spectral centroid, spread, rolloff and entropy from a Welch PSD."""
    spectrum = power_spectrum(x, fs, config)
    if spectrum is None:
        return {}
    freqs, psd = spectrum
    if psd.size < 2:
        return {}

    band = psd[1:]  # drop DC so the centroid is not dragged towards zero
    freq_band = freqs[1:]
    total = float(np.sum(band))
    if total <= 0.0:
        return {
            "dominant_freq_hz": 0.0,
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_rolloff95_hz": 0.0,
            "spectral_entropy": 0.0,
        }

    centroid = float(np.sum(freq_band * band) / total)
    variance = float(np.sum(band * np.square(freq_band - centroid)) / total)
    cumulative = np.cumsum(band) / total
    rolloff_index = int(np.searchsorted(cumulative, 0.95))
    rolloff_index = min(rolloff_index, freq_band.size - 1)

    probabilities = band / total
    positive = probabilities[probabilities > 0]
    if positive.size > 1:
        # Normalised so a flat spectrum scores 1.0 and a single tone scores 0.0.
        entropy = float(-np.sum(positive * np.log2(positive)) / np.log2(positive.size))
    else:
        entropy = 0.0

    return {
        "dominant_freq_hz": float(freq_band[int(np.argmax(band))]),
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": float(np.sqrt(max(variance, 0.0))),
        "spectral_rolloff95_hz": float(freq_band[rolloff_index]),
        "spectral_entropy": entropy,
    }


def tonal_peaks(
    x: np.ndarray,
    fs: float,
    config: Optional[FeatureConfig] = None,
    *,
    prominence_ratio: float = 4.0,
    max_peaks: int = 8,
) -> List[Tuple[float, float]]:
    """Frequencies where the PSD stands clearly above the broadband floor.

    Returns ``(frequency_hz, power_over_floor)`` pairs, strongest first.  The
    median PSD is used as the floor, so a white-noise background does not
    produce peaks while a harmonic or a mains tone does.  This is what lets the
    pipeline warn when a real tone sits above a configured cutoff, instead of
    quietly filtering it away.
    """
    spectrum = power_spectrum(x, fs, config)
    if spectrum is None:
        return []
    freqs, psd = spectrum
    if psd.size < 8:
        return []
    floor = float(np.median(psd))
    if not np.isfinite(floor) or floor <= 0.0:
        return []
    threshold = prominence_ratio * floor
    indices, _ = sps.find_peaks(
        psd, height=threshold, prominence=threshold / 2.0, distance=2
    )
    if indices.size == 0:
        return []
    strengths = [(float(freqs[i]), float(psd[i] / floor)) for i in indices if freqs[i] > 0.0]
    strengths.sort(key=lambda item: item[1], reverse=True)
    return strengths[:max_peaks]


def total_harmonic_distortion(x: np.ndarray, fs: float, harmonics: int = 5) -> float:
    """Ratio of harmonic energy to the fundamental, estimated from an FFT.

    The record is Hann-windowed first, which leaks a little energy into
    neighbouring bins, so treat the result as an indicator rather than a
    laboratory-grade measurement.
    """
    data = as_1d_float(x)
    if data.size < 8 or fs <= 0:
        return 0.0
    windowed = data * np.hanning(data.size)
    magnitude = np.abs(np.fft.rfft(windowed))
    if magnitude.size < 3:
        return 0.0
    fundamental_index = int(np.argmax(magnitude[1:])) + 1
    fundamental = float(magnitude[fundamental_index])
    if fundamental <= 0.0:
        return 0.0
    harmonic_power = 0.0
    for order in range(2, int(harmonics) + 1):
        index = fundamental_index * order
        if index >= magnitude.size:
            break
        harmonic_power += float(magnitude[index]) ** 2
    return float(np.sqrt(harmonic_power) / fundamental)


def extract_features(
    x: np.ndarray, fs: float, config: Optional[FeatureConfig] = None
) -> Dict[str, float]:
    """Full feature vector for one channel."""
    config = config or FeatureConfig()
    data = as_1d_float(x)
    features: Dict[str, float] = {"sample_rate_hz": float(fs)}
    features.update(time_domain_features(data))
    features.update(spectral_features(data, fs, config))
    features["duration_s"] = safe_div(float(data.size), float(fs)) if fs > 0 else 0.0
    features["thd"] = total_harmonic_distortion(data, fs, config.harmonics)
    return features
