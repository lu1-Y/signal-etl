"""Filter registry, parameter validation and frequency-domain behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from signal_etl.config import FilterSpec
from signal_etl.errors import FilterError
from signal_etl.filters import (
    FILTERS,
    apply_chain,
    available_filters,
    butter_bandpass,
    butter_bandstop,
    butter_highpass,
    butter_lowpass,
    ewm,
    gaussian,
    median,
    moving_average,
    notch,
    register,
    savgol,
)

FS = 2000.0
ALL_STAGES = (
    "moving_average",
    "median",
    "savgol",
    "gaussian",
    "ewm",
    "butter_lowpass",
    "butter_highpass",
    "butter_bandpass",
    "butter_bandstop",
    "notch",
)


def tone(freq: float, *, seconds: float = 0.5, fs: float = FS, amplitude: float = 1.0) -> np.ndarray:
    times = np.arange(int(round(fs * seconds)), dtype=np.float64) / fs
    return amplitude * np.sin(2 * np.pi * freq * times)


def phase_shift(y: np.ndarray, freq: float, *, fs: float = FS) -> float:
    """Phase offset of ``y`` relative to ``sin(2 pi f t)``, from a least-squares fit.

    Only the second half of the record is used, so any start-up transient of a
    causal fallback does not masquerade as a phase shift.
    """
    times = np.arange(y.size, dtype=np.float64) / fs
    window = slice(y.size // 2, None)
    basis = np.column_stack(
        [np.sin(2 * np.pi * freq * times[window]), np.cos(2 * np.pi * freq * times[window])]
    )
    coefficients, *_ = np.linalg.lstsq(basis, y[window], rcond=None)
    return float(np.arctan2(coefficients[1], coefficients[0]))


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
def test_registry_publishes_the_documented_stage_set():
    names = available_filters()
    assert names == tuple(sorted(names))
    assert set(names) == set(FILTERS)
    for expected in ALL_STAGES:
        assert expected in names


def test_register_refuses_to_shadow_an_existing_stage():
    with pytest.raises(FilterError, match="already registered"):
        register("median")(lambda x, fs: x)
    assert FILTERS["median"] is median  # the rejected registration changed nothing


def test_every_stage_preserves_the_sample_grid_and_stays_finite():
    """The contract that makes stages composable in any order."""
    rng = np.random.default_rng(0)
    seconds = 0.4
    x = (
        tone(32.0, seconds=seconds)
        + tone(50.0, seconds=seconds, amplitude=0.3)
        + tone(800.0, seconds=seconds, amplitude=0.4)
        + rng.normal(0.0, 0.2, int(round(FS * seconds)))
    )
    params = {
        "butter_lowpass": {"cutoff": 200.0},
        "butter_highpass": {"cutoff": 5.0},
        "butter_bandpass": {"low": 20.0, "high": 300.0},
        "butter_bandstop": {"low": 45.0, "high": 55.0},
        "notch": {"freq": 50.0},
    }
    for name in ALL_STAGES:
        produced = FILTERS[name](x, FS, **params.get(name, {}))
        assert produced.shape == x.shape, name
        assert np.isfinite(produced).all(), name


# --------------------------------------------------------------------------
# frequency behaviour
# --------------------------------------------------------------------------
def test_lowpass_keeps_the_passband_and_removes_the_stopband():
    wanted = tone(20.0)
    unwanted = tone(800.0, amplitude=0.5)
    tail = slice(int(wanted.size * 0.5), None)
    filtered = butter_lowpass(wanted + unwanted, FS, cutoff=150.0, order=4)
    assert np.std(filtered[tail]) == pytest.approx(np.std(wanted[tail]), rel=0.05)
    assert np.std(butter_lowpass(unwanted, FS, cutoff=150.0, order=4)[tail]) < 0.02


def test_highpass_drops_drift_and_bandstop_drops_one_band():
    times = np.arange(int(FS * 0.5), dtype=np.float64) / FS
    drift = 3.0 * times
    carrier = tone(200.0, seconds=0.5)
    tail = slice(int(times.size * 0.5), None)
    assert abs(float(np.mean(butter_highpass(drift + carrier, FS, cutoff=10.0)[tail]))) < 0.2

    jammed = carrier + tone(300.0, seconds=0.5)
    stopped = butter_bandstop(jammed, FS, low=280.0, high=320.0, order=4)
    assert np.std(stopped[tail]) < np.std(jammed[tail]) * 0.75
    passed = butter_bandpass(jammed, FS, low=280.0, high=320.0, order=4)
    assert np.std(passed[tail]) < np.std(jammed[tail]) * 0.75


def test_iir_stages_are_zero_phase_so_peaks_do_not_move_in_time():
    """A causal Butterworth near its cutoff would shift this by well over a radian."""
    x = tone(120.0)
    assert abs(phase_shift(butter_lowpass(x, FS, cutoff=150.0, order=4), 120.0)) < 0.05
    assert abs(phase_shift(notch(x, FS, freq=50.0, q=30.0), 120.0)) < 0.05


def test_notch_removes_the_mains_tone_and_leaves_its_neighbours_alone():
    signal = tone(32.0)
    hum = tone(50.0)
    # Measured over the second half so the narrow notch's ringing transient,
    # which is real but short, does not dominate the number.
    tail = slice(int(signal.size * 0.5), None)
    cleaned = notch(signal + hum, FS, freq=50.0, q=30.0)
    assert np.std(cleaned[tail]) == pytest.approx(np.std(signal[tail]), rel=0.10)
    residual = np.std(notch(hum, FS, freq=50.0, q=30.0)[tail])
    assert residual < 0.25 * np.std(hum[tail])


def test_median_removes_impulses_without_smearing_a_step_edge():
    x = np.concatenate([np.zeros(100), np.ones(100)])
    x[50] = 12.0
    x[150] = -12.0
    produced = median(x, FS, window=5)
    assert produced.size == x.size
    assert produced[50] == pytest.approx(0.0)
    assert produced[150] == pytest.approx(1.0)
    assert produced[120] == pytest.approx(1.0)  # the step itself survives


def test_moving_average_preserves_a_constant_and_shrinks_white_noise():
    assert np.allclose(moving_average(np.full(200, 3.0), FS, window=9), 3.0)
    noisy = np.random.default_rng(5).normal(0.0, 1.0, 4000)
    smoothed = moving_average(noisy, FS, window=9)
    assert smoothed.size == noisy.size
    assert np.std(smoothed) < np.std(noisy) / 2.0


def test_savgol_reproduces_a_polynomial_it_can_exactly_fit():
    index = np.arange(200, dtype=np.float64)
    parabola = 2.0 + 0.5 * index - 0.001 * index**2
    assert np.allclose(savgol(parabola, FS, window=15, polyorder=3), parabola, atol=1e-7)


def test_gaussian_smooths_more_as_sigma_grows():
    noisy = np.random.default_rng(2).normal(0.0, 1.0, 2000)
    assert np.std(gaussian(noisy, FS, sigma=6.0)) < np.std(gaussian(noisy, FS, sigma=1.0)) < np.std(noisy)


def test_ewm_is_a_causal_one_pass_filter():
    x = np.zeros(100)
    x[50] = 1.0
    produced = ewm(x, FS, alpha=0.5)
    assert produced[49] == pytest.approx(0.0)  # nothing leaks backwards
    assert produced[50] == pytest.approx(0.5)
    assert produced[51] == pytest.approx(0.25)


def test_short_records_fall_back_to_causal_filtering_instead_of_raising():
    short = tone(20.0, seconds=0.004)  # 8 samples: too short for filtfilt padding
    assert short.size == 8
    for produced in (
        butter_lowpass(short, FS, cutoff=150.0, order=4),
        butter_highpass(short, FS, cutoff=5.0, order=4),
        butter_bandpass(short, FS, low=20.0, high=300.0),
        butter_bandstop(short, FS, low=45.0, high=55.0),
        notch(short, FS, freq=50.0),
    ):
        assert produced.shape == short.shape
        assert np.isfinite(produced).all()


def test_degenerate_inputs_are_returned_unchanged():
    tiny = np.array([1.0, 2.0])
    for func in (moving_average, median, savgol, gaussian):
        produced = func(tiny, FS)
        assert produced.shape == tiny.shape
        assert np.allclose(produced, tiny)


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def test_invalid_parameters_produce_actionable_messages():
    x = tone(20.0, seconds=0.1)
    with pytest.raises(FilterError, match="sample rate must be finite and positive"):
        moving_average(x, 0.0)
    with pytest.raises(FilterError, match="outside the usable range"):
        butter_lowpass(x, 200.0, cutoff=150.0)  # Nyquist is 100 Hz here
    with pytest.raises(FilterError, match="outside the usable range"):
        butter_highpass(x, FS, cutoff=1500.0)
    with pytest.raises(FilterError, match="order must be within"):
        butter_lowpass(x, FS, cutoff=100.0, order=99)
    with pytest.raises(FilterError, match="must satisfy 0 < low < high"):
        butter_bandpass(x, FS, low=600.0, high=200.0)
    with pytest.raises(FilterError, match="must satisfy 0 < low < high"):
        butter_bandstop(x, FS, low=10.0, high=1500.0)
    with pytest.raises(FilterError, match="alpha must be within"):
        ewm(x, FS, alpha=0.0)
    with pytest.raises(FilterError, match="sigma must be positive"):
        gaussian(x, FS, sigma=-1.0)
    with pytest.raises(FilterError, match="polyorder must be >= 0"):
        savgol(x, FS, polyorder=-1)
    with pytest.raises(FilterError, match="q must be positive"):
        notch(x, FS, freq=50.0, q=0.0)


# --------------------------------------------------------------------------
# chaining
# --------------------------------------------------------------------------
def test_apply_chain_runs_stages_in_order_and_records_diagnostics():
    rng = np.random.default_rng(11)
    x = (
        tone(32.0)
        + tone(800.0, amplitude=0.6)
        + rng.normal(0.0, 0.2, int(round(FS * 0.5)))
    )
    specs = (FilterSpec("median", {"window": 5}), FilterSpec("butter_lowpass", {"cutoff": 150.0}))
    traced = apply_chain(x, FS, specs, trace=True)
    assert traced.output.shape == x.shape
    assert [stage.name for stage in traced.stages] == ["median", "butter_lowpass"]
    for stage in traced.stages:
        assert stage.rms_in > 0.0
        assert stage.residual_rms > 0.0  # every stage actually did something
        assert stage.rms_out <= stage.rms_in  # and none of them amplify
        assert stage.removed_db <= 0.0
    # Each stage sees exactly what the previous one produced.
    assert traced.stages[1].rms_in == pytest.approx(traced.stages[0].rms_out)
    assert np.std(traced.output) < np.std(x)
    assert apply_chain(x, FS, specs).stages == ()  # tracing is opt-in


def test_apply_chain_rejects_broken_inputs_and_chains():
    x = tone(20.0, seconds=0.1)
    with pytest.raises(FilterError, match="filter chain is empty"):
        apply_chain(x, FS, ())
    with pytest.raises(FilterError, match="cannot filter an empty signal"):
        apply_chain(np.array([]), FS, (FilterSpec("median"),))
    with pytest.raises(FilterError, match="no finite samples"):
        apply_chain(np.full(64, np.nan), FS, (FilterSpec("median"),))
    with pytest.raises(FilterError, match="unknown filter 'magic'"):
        apply_chain(x, FS, (FilterSpec("magic"),))
    # A FilterError from a stage is re-raised as-is, keeping its own message.
    with pytest.raises(FilterError, match="outside the usable range"):
        apply_chain(x, 200.0, (FilterSpec("butter_lowpass", {"cutoff": 150.0}),))


def test_a_stage_receiving_bad_keyword_arguments_is_wrapped_with_its_params():
    x = tone(20.0, seconds=0.1)
    with pytest.raises(FilterError, match=r"filter 'median' failed with params"):
        apply_chain(x, FS, (FilterSpec("median", {"windows": 5}),))


def test_a_stage_that_breaks_the_contract_is_caught(monkeypatch):
    x = tone(20.0, seconds=0.1)
    monkeypatch.setitem(FILTERS, "_nan", lambda values, fs: np.full(values.shape, np.nan))
    with pytest.raises(FilterError, match="produced non-finite output"):
        apply_chain(x, FS, (FilterSpec("_nan"),))

    monkeypatch.setitem(FILTERS, "_shrink", lambda values, fs: values[:-1])
    with pytest.raises(FilterError, match="changed the sample count"):
        apply_chain(x, FS, (FilterSpec("_shrink"),))
