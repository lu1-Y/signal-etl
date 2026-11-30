"""Tests for :mod:`signal_etl.pipeline`."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signal_etl.config import FilterSpec, PipelineConfig, default_filter_chain
from signal_etl.errors import LoadError
from signal_etl.pipeline import (
    ChannelResult,
    _passband_limit,
    _passband_warnings,
    _resolve_jobs,
    process_file,
    run_batch,
    run_directory,
)
from signal_etl.sample_data import Dataset

OK_STEMS = ("vib_01_baseline", "vib_02_mains_hum", "vib_09_dual_channel")
FAILED_STEMS = ("vib_11_corrupt_log", "vib_12_low_sample_rate")


# --------------------------------------------------------------------------
# job planning
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("jobs", "total", "expected"),
    [(1, 10, 1), (4, 10, 4), (8, 3, 3), (0, 5, 1), (-2, 5, 1), (4, 1, 1), (4, 0, 1)],
)
def test_resolve_jobs_never_exceeds_the_work_available(jobs: int, total: int, expected: int) -> None:
    assert _resolve_jobs(jobs, total) == expected


# --------------------------------------------------------------------------
# passband reasoning
# --------------------------------------------------------------------------
def test_passband_limit_of_the_default_chain_is_the_lowpass() -> None:
    assert _passband_limit(default_filter_chain()) == ("butter_lowpass", 150.0)


def test_passband_limit_ignores_stages_that_keep_the_whole_band() -> None:
    specs = (FilterSpec("median", {"window": 5}), FilterSpec("savgol", {"window": 9, "polyorder": 3}))
    assert _passband_limit(specs) is None


def test_passband_limit_picks_the_tightest_edge() -> None:
    specs = (
        FilterSpec("butter_lowpass", {"cutoff": 200.0}),
        FilterSpec("butter_bandpass", {"low": 20.0, "high": 80.0}),
        FilterSpec("butter_lowpass", {"cutoff": 120.0}),
    )
    assert _passband_limit(specs) == ("butter_bandpass", 80.0)


def test_passband_limit_skips_specs_without_the_parameter() -> None:
    assert _passband_limit((FilterSpec("butter_lowpass", {}),)) is None
    assert _passband_limit((FilterSpec("butter_lowpass", {"cutoff": "abc"}),)) is None


# --------------------------------------------------------------------------
# single file
# --------------------------------------------------------------------------
def test_process_file_returns_channels_stages_and_a_frame(path_for) -> None:
    result = process_file(path_for("vib_01_baseline"))

    assert result.ok and result.status == "ok" and result.error is None
    assert result.name == "vib_01_baseline.csv"
    assert [channel.name for channel in result.channels] == ["accel_x"]
    assert result.sample_rate == pytest.approx(2000.0)

    channel = result.primary
    assert channel.raw.shape == channel.denoised.shape
    assert len(channel.stages) == len(default_filter_chain())
    assert channel.snr_denoised_db > channel.snr_raw_db
    assert channel.snr_gain_db == pytest.approx(channel.snr_denoised_db - channel.snr_raw_db)
    assert channel.removed_db <= 0.0

    assert list(result.frame.columns) == ["time", "accel_x_raw", "accel_x_denoised"]
    assert result.frame["time"].is_monotonic_increasing


def test_process_file_describes_every_channel_of_a_multi_channel_export(path_for) -> None:
    result = process_file(path_for("vib_09_dual_channel"))
    assert [channel.name for channel in result.channels] == ["vib_a", "vib_b"]
    assert result.stats.rows_in > 0


def test_manifest_row_is_flat_finite_and_counts_channels(path_for) -> None:
    row = process_file(path_for("vib_09_dual_channel")).manifest_row()
    assert row["channels"] == 2
    assert row["channel_names"] == "vib_a,vib_b"
    assert row["status"] == "ok"
    assert row["error"] == ""
    numeric = [value for value in row.values() if isinstance(value, float)]
    assert numeric and all(math.isfinite(value) for value in numeric)


def test_feature_rows_carry_raw_and_denoised_prefixes(path_for) -> None:
    rows = process_file(path_for("vib_01_baseline")).feature_rows()
    assert len(rows) == 1
    keys = set(rows[0])
    assert "raw__rms" in keys and "denoised__rms" in keys
    assert "raw__dominant_freq_hz" in keys and "denoised__dominant_freq_hz" in keys


def test_stage_rows_are_one_per_filter_in_order(path_for) -> None:
    rows = process_file(path_for("vib_01_baseline")).stage_rows()
    assert [row["stage"] for row in rows] == [1, 2, 3, 4]
    assert [row["filter"] for row in rows] == [spec.name for spec in default_filter_chain()]


# --------------------------------------------------------------------------
# failure isolation
# --------------------------------------------------------------------------
def test_corrupt_export_fails_without_raising(path_for) -> None:
    result = process_file(path_for("vib_11_corrupt_log"))
    assert result.status == "failed" and not result.ok
    assert "no usable numeric channel column" in result.error
    assert result.channels == ()
    assert result.frame is None
    assert result.primary is None
    assert result.manifest_row()["channels"] == 0


def test_sample_rate_below_the_configured_passband_fails(path_for) -> None:
    result = process_file(path_for("vib_12_low_sample_rate"))
    assert result.status == "failed"
    assert "outside the usable range" in result.error


def test_missing_file_fails_with_the_os_error(tmp_path: Path) -> None:
    result = process_file(tmp_path / "does_not_exist.csv")
    assert result.status == "failed"
    assert result.error


# --------------------------------------------------------------------------
# batch
# --------------------------------------------------------------------------
def test_batch_over_the_generated_dataset(dataset_paths: list, batch) -> None:
    assert len(batch.results) == 12
    assert batch.ok_count == 10
    assert batch.failed_count == 2
    assert sorted(item.path.stem for item in batch.failures) == list(FAILED_STEMS)
    assert len(batch.manifest) == 12
    assert set(batch.manifest["status"]) == {"ok", "failed"}


def test_batch_tables_are_tidy(batch) -> None:
    # 8 single-channel + 2 dual-channel records succeed, so 12 channels total.
    assert len(batch.features) == 12
    assert len(batch.stages) == 12 * len(default_filter_chain())
    assert set(batch.features["file"]) == set(batch.stages["file"])
    assert not batch.features.empty


def test_summary_averages_only_the_successful_files(batch) -> None:
    summary = batch.summary()
    assert summary["files_total"] == 12
    assert summary["files_ok"] == 10
    assert summary["files_failed"] == 2
    assert summary["rows_in"] > 0 and summary["rows_out"] > 0
    assert summary["mean_snr_gain_db"] > 0.0
    assert summary["files_per_second"] > 0.0
    assert summary["elapsed_s"] >= 0.0

    manifest = batch.manifest.set_index("file")
    ok_names = [item.path.name for item in batch.results if item.ok]
    expected = float(np.mean(manifest.loc[ok_names, "snr_raw_db"].to_numpy(dtype=np.float64)))
    assert summary["mean_snr_raw_db"] == pytest.approx(expected)


def test_progress_hook_sees_every_file_in_order(dataset_paths: list) -> None:
    seen: list = []
    run_batch(dataset_paths, PipelineConfig(), progress=lambda i, n, r: seen.append((i, n, r.ok)))
    assert [item[0] for item in seen] == list(range(1, 13))
    assert all(item[1] == 12 for item in seen)


def test_parallel_batch_matches_the_serial_batch(dataset_paths: list, batch) -> None:
    parallel = run_batch(dataset_paths, PipelineConfig(), jobs=4)
    assert parallel.ok_count == batch.ok_count
    assert parallel.failed_count == batch.failed_count
    pd.testing.assert_frame_equal(
        parallel.manifest.sort_values("file").reset_index(drop=True),
        batch.manifest.sort_values("file").reset_index(drop=True),
        check_exact=False,
        atol=1e-9,
        rtol=1e-9,
    )


def test_batch_of_an_empty_input_list_still_builds_tables() -> None:
    empty = run_batch([])
    assert empty.results == ()
    assert empty.manifest.empty and empty.features.empty and empty.stages.empty
    assert empty.summary()["files_total"] == 0


# --------------------------------------------------------------------------
# directory discovery
# --------------------------------------------------------------------------
def test_run_directory_discovers_and_processes(dataset: Dataset) -> None:
    result = run_directory(dataset.root / "raw")
    assert len(result.results) == 12
    assert result.ok_count == 10


def test_run_directory_on_an_empty_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(LoadError, match="no CSV/TSV/TXT/DAT inputs"):
        run_directory(tmp_path)


# --------------------------------------------------------------------------
# passband warnings
# --------------------------------------------------------------------------
def _write_tone(path: Path, *freqs: float, fs: float = 2000.0, seconds: float = 0.5) -> Path:
    """Write a record whose only tonal content is at ``freqs``."""
    times = np.arange(int(fs * seconds), dtype=np.float64) / fs
    values = sum(np.sin(2 * np.pi * freq * times) for freq in freqs)
    frame = pd.DataFrame({"time": times, "accel_x": values})
    frame.to_csv(path, index=False)
    return path


def test_tone_above_the_lowpass_cutoff_is_warned_about(tmp_path: Path) -> None:
    result = process_file(_write_tone(tmp_path / "tone.csv", 400.0))
    assert result.ok
    warnings = [item for item in result.warnings if "passband" in item]
    assert len(warnings) == 1
    assert "150 Hz passband" in warnings[0]
    assert "'butter_lowpass'" in warnings[0]
    assert "'accel_x'" in warnings[0]


def test_tone_inside_the_passband_is_not_warned_about(tmp_path: Path) -> None:
    result = process_file(_write_tone(tmp_path / "tone.csv", 40.0))
    assert result.ok
    assert not any("passband" in warning for warning in result.warnings)


def test_warning_names_every_channel_that_loses_content(tmp_path: Path) -> None:
    result = process_file(_write_tone(tmp_path / "tone.csv", 400.0, 700.0))
    assert result.ok
    assert any("passband" in warning for warning in result.warnings)


def _channel(raw: np.ndarray) -> ChannelResult:
    return ChannelResult(
        name="accel_x",
        raw=raw,
        denoised=raw,
        features_raw={},
        features_denoised={},
        stages=(),
        snr_raw_db=0.0,
        snr_denoised_db=0.0,
        snr_gain_db=0.0,
        residual_ratio_db=0.0,
        removed_db=0.0,
    )


def test_no_warning_when_the_cutoff_already_sits_at_nyquist() -> None:
    # A cutoff at or above fs/2 removes nothing, so complaining would be noise.
    fs = 2000.0
    times = np.arange(1000, dtype=np.float64) / fs
    raw = np.sin(2 * np.pi * 400.0 * times)
    specs = (FilterSpec("butter_lowpass", {"cutoff": 1000.0}),)
    assert _passband_warnings([_channel(raw)], specs, fs, PipelineConfig()) == []


def test_no_warning_when_the_chain_keeps_the_whole_band() -> None:
    fs = 2000.0
    times = np.arange(1000, dtype=np.float64) / fs
    raw = np.sin(2 * np.pi * 400.0 * times)
    specs = (FilterSpec("median", {"window": 5}),)
    assert _passband_warnings([_channel(raw)], specs, fs, PipelineConfig()) == []


def test_config_overrides_reach_the_filter_chain(tmp_path: Path) -> None:
    source = _write_tone(tmp_path / "tone.csv", 400.0)
    config = replace(PipelineConfig(), filters=(FilterSpec("median", {"window": 5}),))
    result = process_file(source, config)
    assert len(result.primary.stages) == 1
    assert result.primary.stages[0].name == "median"
