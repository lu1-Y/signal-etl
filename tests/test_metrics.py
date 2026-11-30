"""Tests for :mod:`signal_etl.metrics`."""

from __future__ import annotations

import numpy as np
import pytest

from signal_etl import metrics


def sine(fs: float, freq: float, seconds: float = 1.0, amplitude: float = 1.0) -> np.ndarray:
    times = np.arange(int(round(fs * seconds)), dtype=np.float64) / fs
    return amplitude * np.sin(2 * np.pi * freq * times)


# --------------------------------------------------------------------------
# amplitude and dB helpers
# --------------------------------------------------------------------------
def test_rms_of_constant_and_zeros() -> None:
    assert metrics.rms(np.full(64, 3.0)) == pytest.approx(3.0)
    assert metrics.rms(np.zeros(64)) == 0.0
    assert metrics.rms(np.array([])) == 0.0


def test_power_db_maps_amplitude_to_decibels() -> None:
    assert metrics.power_db(np.ones(16)) == pytest.approx(0.0)
    assert metrics.power_db(np.full(16, 10.0)) == pytest.approx(20.0)


def test_power_db_of_silence_hits_the_floor() -> None:
    assert metrics.power_db(np.zeros(16)) == -metrics.MAX_SNR_DB


def test_to_db_clips_both_ends() -> None:
    assert metrics.to_db(1.0) == pytest.approx(0.0)
    assert metrics.to_db(100.0) == pytest.approx(20.0)
    assert metrics.to_db(1e30) == metrics.MAX_SNR_DB
    assert metrics.to_db(0.0) == -metrics.MAX_SNR_DB
    assert metrics.to_db(float("nan")) == -metrics.MAX_SNR_DB


# --------------------------------------------------------------------------
# reference-free SNR estimator
# --------------------------------------------------------------------------
def test_noise_sigma_estimator_recovers_white_noise_level() -> None:
    noise = np.random.default_rng(3).normal(0.0, 1.0, size=20000)
    assert metrics.estimate_noise_sigma(noise) == pytest.approx(1.0, abs=0.05)


def test_noise_sigma_estimator_ignores_impulse_spikes() -> None:
    rng = np.random.default_rng(4)
    base = rng.normal(0.0, 1.0, size=20000)
    spiked = base.copy()
    spiked[rng.choice(spiked.size, size=40, replace=False)] += 300.0
    plain = metrics.estimate_noise_sigma(base)
    assert metrics.estimate_noise_sigma(spiked) == pytest.approx(plain, rel=0.1)


def test_noise_sigma_of_short_or_empty_input() -> None:
    assert metrics.estimate_noise_sigma(np.array([1.0, 2.0])) == 0.0
    assert metrics.estimate_noise_sigma(np.array([])) == 0.0


def test_clean_smooth_sine_scores_high_but_is_not_maxed_out() -> None:
    # A slowly varying tone still has finite first differences, so the estimator
    # reports a large but finite SNR rather than the ceiling.
    value = metrics.estimate_snr_db(sine(1000.0, 5.0))
    assert 20.0 < value < metrics.MAX_SNR_DB


def test_snr_drops_when_white_noise_is_added() -> None:
    clean = sine(1000.0, 5.0)
    noisy = clean + np.random.default_rng(5).normal(0.0, 0.2, size=clean.size)
    assert metrics.estimate_snr_db(noisy) < metrics.estimate_snr_db(clean) - 15.0


def test_pure_noise_scores_below_zero_db() -> None:
    noise = np.random.default_rng(6).normal(0.0, 1.0, size=4000)
    assert metrics.estimate_snr_db(noise) < 0.0


def test_snr_degenerate_inputs() -> None:
    assert metrics.estimate_snr_db(np.zeros(64)) == 0.0
    assert metrics.estimate_snr_db(np.array([1.0, 2.0])) == 0.0
    assert metrics.estimate_snr_db(np.array([])) == 0.0


def test_noiseless_ramp_reports_the_ceiling() -> None:
    # A ramp has constant first differences, so the MAD-based noise estimate is
    # exactly zero and the ratio is capped instead of dividing by zero.
    assert metrics.estimate_snr_db(np.arange(64, dtype=np.float64)) == metrics.MAX_SNR_DB


# --------------------------------------------------------------------------
# kept / removed energy
# --------------------------------------------------------------------------
def test_kept_to_removed_of_unchanged_signal_is_the_floor() -> None:
    data = sine(1000.0, 40.0)
    assert metrics.kept_to_removed_db(data, data) == -metrics.MAX_SNR_DB


def test_kept_to_removed_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same non-zero length"):
        metrics.kept_to_removed_db(np.ones(10), np.ones(9))
    with pytest.raises(ValueError, match="same non-zero length"):
        metrics.kept_to_removed_db(np.array([]), np.array([]))


def test_kept_to_removed_grows_when_less_is_discarded() -> None:
    data = sine(1000.0, 40.0)
    heavy = data + np.random.default_rng(7).normal(0.0, 0.5, size=data.size)
    light = data + np.random.default_rng(7).normal(0.0, 0.1, size=data.size)
    assert metrics.kept_to_removed_db(light, data) > metrics.kept_to_removed_db(heavy, data)


def test_removed_energy_db_bounds() -> None:
    data = sine(1000.0, 40.0)
    assert metrics.removed_energy_db(data, np.zeros_like(data)) == pytest.approx(0.0)
    assert metrics.removed_energy_db(data, data) == -metrics.MAX_SNR_DB


# --------------------------------------------------------------------------
# reference-based scoring
# --------------------------------------------------------------------------
def test_rmse_and_mismatched_lengths() -> None:
    assert metrics.rmse(np.ones(8), np.ones(8)) == 0.0
    assert metrics.rmse(np.array([]), np.array([])) == 0.0
    assert metrics.rmse(np.zeros(4), np.full(4, 2.0)) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="equal-length"):
        metrics.rmse(np.ones(8), np.ones(7))


def test_correlation_of_identical_and_degenerate_inputs() -> None:
    data = sine(500.0, 25.0, seconds=0.5)
    assert metrics.correlation(data, data) == pytest.approx(1.0)
    assert metrics.correlation(data, -data) == pytest.approx(-1.0)
    assert metrics.correlation(data, np.zeros_like(data)) == 0.0
    assert metrics.correlation(np.array([1.0]), np.array([1.0])) == 0.0


def test_resample_onto_interpolates_and_clamps_outside_range() -> None:
    source_time = np.array([0.0, 1.0, 2.0])
    source_values = np.array([0.0, 10.0, 20.0])
    grid = np.array([-1.0, 0.5, 3.0])
    result = metrics.resample_onto(grid, source_time, source_values)
    assert result.tolist() == pytest.approx([0.0, 5.0, 20.0])


def test_resample_onto_rejects_inconsistent_sources() -> None:
    with pytest.raises(ValueError, match="same non-zero length"):
        metrics.resample_onto(np.array([0.0]), np.array([0.0, 1.0]), np.array([1.0]))


def test_compare_with_truth_on_perfect_reconstruction_reports_ceiling() -> None:
    times = np.arange(256, dtype=np.float64) / 256.0
    truth = sine(256.0, 20.0, seconds=1.0)
    scored = metrics.compare_with_truth(times, truth, times, truth)
    assert scored["rmse_after"] == 0.0
    assert scored["corr_after"] == pytest.approx(1.0)
    assert scored["true_snr_db"] == metrics.MAX_SNR_DB
    assert "rmse_before" not in scored


def test_compare_with_truth_scores_improvement_against_raw_input() -> None:
    rng = np.random.default_rng(8)
    times = np.arange(1000, dtype=np.float64) / 1000.0
    truth = sine(1000.0, 30.0)
    raw = truth + rng.normal(0.0, 0.4, size=truth.size)
    denoised = truth + rng.normal(0.0, 0.05, size=truth.size)

    scored = metrics.compare_with_truth(times, truth, times, denoised, raw_values=raw, raw_time=times)

    assert scored["rmse_after"] < scored["rmse_before"]
    assert scored["rmse_reduction_pct"] > 80.0
    assert scored["corr_after"] > scored["corr_before"]
    assert scored["true_snr_db"] > 20.0
    assert all(np.isfinite(scored[key]) for key in scored)


def test_compare_with_truth_defaults_to_est_time_for_raw_grid() -> None:
    rng = np.random.default_rng(9)
    times = np.arange(500, dtype=np.float64) / 500.0
    truth = sine(500.0, 25.0)
    raw = truth + rng.normal(0.0, 0.3, size=truth.size)
    scored = metrics.compare_with_truth(times, truth, times, truth, raw_values=raw)
    assert scored["rmse_before"] == pytest.approx(metrics.rmse(truth, raw))
