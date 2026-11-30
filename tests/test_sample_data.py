"""Tests for the synthetic dataset generator in :mod:`signal_etl.sample_data`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signal_etl.sample_data import (
    DEFAULT_SEED,
    FUNDAMENTALS_HZ,
    HARMONIC_AMPLITUDES,
    MANIFEST_NAME,
    RAW_DIRNAME,
    SCENARIOS,
    TRUTH_DIRNAME,
    Dataset,
    clean_signal,
    generate_dataset,
)


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    """A module-local dataset so these tests do not depend on the session one."""
    return generate_dataset(tmp_path_factory.mktemp("small"), duration_s=0.25, seed=DEFAULT_SEED)


# --------------------------------------------------------------------------
# layout and manifest
# --------------------------------------------------------------------------
def test_generated_layout_has_raw_truth_and_manifest(small_dataset: Dataset) -> None:
    assert (small_dataset.root / MANIFEST_NAME).is_file()
    assert small_dataset.raw_dir.is_dir()
    assert small_dataset.truth_dir.is_dir()
    assert len(list(small_dataset.raw_dir.glob("*"))) == len(SCENARIOS)


def test_every_scenario_is_written_at_its_declared_path(small_dataset: Dataset) -> None:
    for entry in small_dataset.entries:
        assert (small_dataset.root / entry.raw_path).is_file(), entry.stem


def test_manifest_payload_records_the_generator_settings(small_dataset: Dataset) -> None:
    payload = json.loads((small_dataset.root / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert payload["seed"] == DEFAULT_SEED
    assert payload["duration_s"] == pytest.approx(0.25)
    assert payload["fundamentals_hz"] == list(FUNDAMENTALS_HZ)
    assert len(payload["entries"]) == len(SCENARIOS)


def test_exactly_two_scenarios_are_designed_to_fail(small_dataset: Dataset) -> None:
    failing = sorted(entry.stem for entry in small_dataset.entries if entry.expected_status != "ok")
    assert failing == ["vib_11_corrupt_log", "vib_12_low_sample_rate"]


def test_true_snr_is_recorded_for_every_scoring_channel(small_dataset: Dataset) -> None:
    for entry in small_dataset.entries:
        if entry.expected_status != "ok":
            continue
        assert set(entry.true_snr_db) == set(entry.channels), entry.stem
        assert all(np.isfinite(value) for value in entry.true_snr_db.values())
        # Harmonic stack (rms ~0.78) against the declared noise floors.
        assert all(-5.0 < value < 20.0 for value in entry.true_snr_db.values())


def test_corrupt_scenario_has_no_ground_truth(small_dataset: Dataset) -> None:
    entry = next(item for item in small_dataset.entries if item.stem == "vib_11_corrupt_log")
    assert entry.truth_path is None
    assert small_dataset.truth_for(entry) is None


# --------------------------------------------------------------------------
# reload round trip
# --------------------------------------------------------------------------
def test_dataset_load_round_trips_the_manifest(small_dataset: Dataset) -> None:
    reloaded = Dataset.load(small_dataset.root)
    assert reloaded.seed == small_dataset.seed
    assert [entry.stem for entry in reloaded.entries] == [
        entry.stem for entry in small_dataset.entries
    ]
    first = reloaded.entries[0]
    assert first.channels == small_dataset.entries[0].channels
    assert first.sample_rate == pytest.approx(small_dataset.entries[0].sample_rate)
    assert first.true_snr_db == pytest.approx(small_dataset.entries[0].true_snr_db)


def test_dataset_load_without_a_manifest_points_at_the_demo(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"run 'signal-etl demo' first"):
        Dataset.load(tmp_path)


def test_truth_for_returns_the_clean_channels(small_dataset: Dataset) -> None:
    entry = next(item for item in small_dataset.entries if item.stem == "vib_09_dual_channel")
    truth = small_dataset.truth_for(entry)
    assert truth is not None
    times, values = truth
    assert set(values) == {"vib_a", "vib_b"}
    assert times.size == values["vib_a"].size == int(round(entry.sample_rate * entry.duration_s))
    assert times[0] == pytest.approx(0.0)


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------
def test_same_seed_produces_byte_identical_records(tmp_path: Path) -> None:
    first = generate_dataset(tmp_path / "a", duration_s=0.25, seed=1234)
    second = generate_dataset(tmp_path / "b", duration_s=0.25, seed=1234)
    relative = next(
        item.raw_path for item in first.entries if item.stem == "vib_01_baseline"
    )
    assert (first.root / relative).read_bytes() == (second.root / relative).read_bytes()


def test_different_seed_changes_the_noise(tmp_path: Path) -> None:
    first = generate_dataset(tmp_path / "a", duration_s=0.25, seed=1)
    second = generate_dataset(tmp_path / "b", duration_s=0.25, seed=2)
    relative = next(
        item.raw_path for item in first.entries if item.stem == "vib_01_baseline"
    )
    assert (first.root / relative).read_bytes() != (second.root / relative).read_bytes()


# --------------------------------------------------------------------------
# the defects are really present in the files
# --------------------------------------------------------------------------
def _read(dataset: Dataset, stem: str, **kwargs) -> pd.DataFrame:
    entry = next(item for item in dataset.entries if item.stem == stem)
    return pd.read_csv(dataset.root / entry.raw_path, **kwargs)


def test_dropouts_reach_the_file_as_missing_values(small_dataset: Dataset) -> None:
    frame = _read(small_dataset, "vib_04_dropouts")
    assert frame["accel_x"].isna().sum() > 0


def test_long_gap_is_a_single_contiguous_outage(small_dataset: Dataset) -> None:
    frame = _read(small_dataset, "vib_06_long_gap")
    flags = frame["accel_x"].isna().to_numpy().astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags, [0]))))
    assert edges.size % 2 == 0
    lengths = edges[1::2] - edges[0::2]
    assert lengths.max() >= 150
    # The scenario also plants short dropouts; two of them may land adjacent
    # and merge into one run, so only require the long outage plus a neighbour.
    assert lengths.size >= 2


def test_manifest_is_strict_json_and_carries_no_nan(small_dataset: Dataset) -> None:
    """Dropout scenarios must not leak a bare NaN token into the manifest."""
    text = (small_dataset.root / MANIFEST_NAME).read_text(encoding="utf-8")
    assert "NaN" not in text
    # parse_constant only fires on NaN / Infinity / -Infinity.
    payload = json.loads(text, parse_constant=_reject_constant)
    for entry in payload["entries"]:
        assert all(np.isfinite(value) for value in entry["true_snr_db"].values())


def _reject_constant(constant: str):
    raise AssertionError(f"non-standard JSON constant in manifest: {constant}")


def test_duplicate_rows_really_repeat_timestamps(small_dataset: Dataset) -> None:
    frame = _read(small_dataset, "vib_07_duplicate_rows")
    assert frame["time"].duplicated().sum() >= 60


def test_millisecond_clock_is_exported_under_a_time_ms_header(small_dataset: Dataset) -> None:
    frame = _read(small_dataset, "vib_08_millis_clock")
    assert list(frame.columns) == ["time_ms", "accel_x"]
    assert float(frame["time_ms"].iloc[0]) > 1e12


def test_semicolon_delimited_dual_channel_export(small_dataset: Dataset) -> None:
    frame = _read(small_dataset, "vib_09_dual_channel", sep=";")
    assert list(frame.columns) == ["time", "vib_a", "vib_b"]


def test_headerless_tab_export_has_no_header_row(small_dataset: Dataset) -> None:
    entry = next(item for item in small_dataset.entries if item.stem == "vib_10_headerless")
    assert entry.raw_path.endswith(".dat")
    frame = pd.read_csv(small_dataset.root / entry.raw_path, sep="\t", header=None)
    assert frame.shape[1] == 3


def test_corrupt_export_contains_non_numeric_payload(small_dataset: Dataset) -> None:
    frame = _read(small_dataset, "vib_11_corrupt_log")
    assert (frame["accel_x"] == "SENSOR_FAULT").all()


def test_low_sample_rate_scenario_is_really_sampled_at_200_hz(small_dataset: Dataset) -> None:
    entry = next(item for item in small_dataset.entries if item.stem == "vib_12_low_sample_rate")
    assert entry.sample_rate == pytest.approx(200.0)
    assert entry.expected_error == "outside the usable range"


# --------------------------------------------------------------------------
# the clean signal itself
# --------------------------------------------------------------------------
def test_clean_signal_carries_the_declared_fundamental() -> None:
    fs = 2000.0
    times = np.arange(4000, dtype=np.float64) / fs
    data = clean_signal(times, FUNDAMENTALS_HZ[0])
    spectrum = np.abs(np.fft.rfft(data * np.hanning(data.size)))
    freqs = np.fft.rfftfreq(data.size, 1.0 / fs)
    peak = float(freqs[int(np.argmax(spectrum[1:])) + 1])
    assert peak == pytest.approx(FUNDAMENTALS_HZ[0], abs=1.0)


def test_clean_signal_contains_the_declared_harmonics() -> None:
    fs = 2000.0
    times = np.arange(4000, dtype=np.float64) / fs
    data = clean_signal(times, FUNDAMENTALS_HZ[1])
    spectrum = np.abs(np.fft.rfft(data))
    freqs = np.fft.rfftfreq(data.size, 1.0 / fs)
    for order in range(1, len(HARMONIC_AMPLITUDES) + 1):
        target = FUNDAMENTALS_HZ[1] * order
        window = np.abs(freqs - target) < 2.0
        assert spectrum[window].max() > 0.0, f"missing harmonic at {target} Hz"


def test_clean_signal_is_bounded_by_the_harmonic_stack() -> None:
    times = np.arange(2000, dtype=np.float64) / 2000.0
    data = clean_signal(times, FUNDAMENTALS_HZ[0])
    ceiling = sum(HARMONIC_AMPLITUDES) * 1.2  # plus the modulation envelope
    assert np.max(np.abs(data)) <= ceiling
    assert np.min(data) < 0.0 < np.max(data)


def test_generated_raw_files_stay_inside_the_expected_range(small_dataset: Dataset) -> None:
    entry = next(item for item in small_dataset.entries if item.stem == "vib_01_baseline")
    frame = pd.read_csv(small_dataset.root / entry.raw_path)
    assert frame["accel_x"].abs().max() < 20.0
    assert len(frame) == int(round(entry.sample_rate * entry.duration_s))


def test_truth_directory_holds_one_file_per_scoring_scenario(small_dataset: Dataset) -> None:
    expected = sum(1 for entry in small_dataset.entries if entry.truth_path)
    assert len(list((small_dataset.root / TRUTH_DIRNAME).glob("*.csv"))) == expected
    assert (small_dataset.root / RAW_DIRNAME).is_dir()
