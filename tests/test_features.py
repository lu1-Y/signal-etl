"""Tests for :mod:`signal_etl.features`."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from signal_etl.config import FeatureConfig
from signal_etl.features import (
    extract_features,
    power_spectrum,
    spectral_features,
    time_domain_features,
    tonal_peaks,
    total_harmonic_distortion,
)

FS = 2000.0
FINE = FeatureConfig(welch_segments=1024)


def sine(freq: float, *, fs: float = FS, seconds: float = 1.0, amplitude: float = 1.0) -> np.ndarray:
    times = np.arange(int(round(fs * seconds)), dtype=np.float64) / fs
    return amplitude * np.sin(2 * np.pi * freq * times)


# --------------------------------------------------------------------------
# time domain
# --------------------------------------------------------------------------
def test_time_domain_of_a_known_sine() -> None:
    features = time_domain_features(sine(20.0, amplitude=3.0))
    assert features["n_samples"] == 2000.0
    assert features["peak"] == pytest.approx(3.0)
    assert features["peak_to_peak"] == pytest.approx(6.0, abs=1e-3)
    assert features["rms"] == pytest.approx(3.0 / np.sqrt(2.0), rel=1e-3)
    assert features["crest_factor"] == pytest.approx(np.sqrt(2.0), rel=1e-3)
    # Excess kurtosis of a sine is -1.5.
    assert features["kurtosis"] == pytest.approx(-1.5, abs=0.01)
    assert features["skew"] == pytest.approx(0.0, abs=1e-3)
    # 20 Hz over one second crosses zero 40 times.
    assert features["zero_crossing_rate"] == pytest.approx(40.0 / 2000.0, abs=2.0 / 2000.0)


def test_time_domain_of_constant_signal_has_no_crossings() -> None:
    features = time_domain_features(np.full(128, 4.0))
    assert features["rms"] == pytest.approx(4.0)
    assert features["std"] == 0.0
    assert features["crest_factor"] == pytest.approx(1.0)
    assert features["zero_crossing_rate"] == 0.0
    assert features["skew"] == 0.0
    assert features["kurtosis"] == 0.0


def test_time_domain_of_empty_input() -> None:
    assert time_domain_features(np.array([])) == {}


def test_flatlined_channel_stays_finite_and_silent() -> None:
    """A dead channel must not inject NaN into the tables or warn in a batch log."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        features = extract_features(np.full(256, 2.5), FS)
    assert features["skew"] == 0.0
    assert features["kurtosis"] == 0.0
    assert all(np.isfinite(value) for value in features.values())


def test_short_records_skip_the_shape_statistics() -> None:
    tiny = time_domain_features(np.array([1.0, -1.0]))
    assert tiny["skew"] == 0.0
    assert tiny["kurtosis"] == 0.0


# --------------------------------------------------------------------------
# spectrum
# --------------------------------------------------------------------------
def test_power_spectrum_shape_and_nyquist_bound() -> None:
    data = sine(120.0)
    spectrum = power_spectrum(data, FS, FINE)
    assert spectrum is not None
    freqs, psd = spectrum
    assert freqs.size == psd.size
    assert freqs[0] == pytest.approx(0.0)
    assert freqs[-1] <= FS / 2.0 + 1e-9
    assert np.all(psd >= 0.0)


def test_power_spectrum_returns_none_when_too_short_or_unsampled() -> None:
    assert power_spectrum(np.ones(8), FS, FINE) is None
    assert power_spectrum(sine(50.0), 0.0, FINE) is None


def test_spectral_features_locate_a_single_tone() -> None:
    features = spectral_features(sine(20.0), FS, FINE)
    assert features["dominant_freq_hz"] == pytest.approx(20.0, abs=2.0)
    assert features["spectral_centroid_hz"] == pytest.approx(20.0, abs=2.0)
    assert features["spectral_bandwidth_hz"] < 10.0
    assert features["spectral_entropy"] < 0.2
    assert features["spectral_rolloff95_hz"] == pytest.approx(20.0, abs=4.0)


def test_spectral_entropy_of_white_noise_is_far_above_a_tone() -> None:
    noise = np.random.default_rng(21).normal(0.0, 1.0, size=8000)
    assert spectral_features(noise, FS, FINE)["spectral_entropy"] > 0.8


def test_spectral_features_of_silence_are_zeroed_not_nan() -> None:
    features = spectral_features(np.zeros(2000), FS, FINE)
    assert features
    assert all(value == 0.0 for value in features.values())


def test_spectral_features_of_a_short_record() -> None:
    assert spectral_features(np.ones(8), FS, FINE) == {}


# --------------------------------------------------------------------------
# tonal peaks
# --------------------------------------------------------------------------
def test_tonal_peaks_are_empty_for_white_noise() -> None:
    noise = np.random.default_rng(22).normal(0.0, 1.0, size=8000)
    assert tonal_peaks(noise, FS, FINE) == []


def test_tonal_peaks_find_harmonics_strongest_first() -> None:
    data = sine(50.0) + 0.4 * sine(100.0) + 0.15 * sine(150.0)
    peaks = tonal_peaks(data, FS, FINE)
    found = [frequency for frequency, _strength in peaks]
    assert found[0] == pytest.approx(50.0, abs=3.0)
    assert any(abs(item - 100.0) < 3.0 for item in found)
    strengths = [strength for _frequency, strength in peaks]
    assert strengths == sorted(strengths, reverse=True)


def test_tonal_peaks_respect_the_cap_and_return_none_for_short_input() -> None:
    assert tonal_peaks(np.ones(8), FS, FINE) == []
    data = sum(sine(40.0 * order) for order in range(1, 9))
    assert len(tonal_peaks(data, FS, FINE, max_peaks=3)) <= 3


# --------------------------------------------------------------------------
# harmonic distortion
# --------------------------------------------------------------------------
def test_thd_is_zero_for_a_pure_on_bin_tone() -> None:
    # 40 Hz lands exactly on an FFT bin for a 2000 Hz / 2000-sample record.
    assert total_harmonic_distortion(sine(40.0), FS) == pytest.approx(0.0, abs=1e-6)


def test_thd_recovers_a_known_second_harmonic() -> None:
    data = sine(40.0) + 0.2 * sine(80.0)
    assert total_harmonic_distortion(data, FS) == pytest.approx(0.2, abs=0.02)


def test_thd_of_degenerate_input() -> None:
    assert total_harmonic_distortion(np.zeros(500), FS) == 0.0
    assert total_harmonic_distortion(sine(40.0), 0.0) == 0.0


# --------------------------------------------------------------------------
# the combined extractor
# --------------------------------------------------------------------------
def test_extract_features_returns_flat_finite_floats() -> None:
    features = extract_features(sine(32.0), FS, FINE)
    assert features["sample_rate_hz"] == FS
    assert features["duration_s"] == pytest.approx(1.0)
    assert set(time_domain_features(sine(32.0))) < set(features)
    assert set(spectral_features(sine(32.0), FS, FINE)) < set(features)
    assert all(isinstance(value, float) for value in features.values())
    assert all(np.isfinite(value) for value in features.values())


def test_extract_features_degrades_gracefully_without_a_sample_rate() -> None:
    features = extract_features(sine(32.0), 0.0)
    assert features["duration_s"] == 0.0
    assert "dominant_freq_hz" not in features
    assert all(np.isfinite(value) for value in features.values())


def test_extract_features_of_an_empty_channel() -> None:
    features = extract_features(np.array([]), FS)
    assert features["sample_rate_hz"] == FS
    assert features["duration_s"] == 0.0
    assert "rms" not in features
