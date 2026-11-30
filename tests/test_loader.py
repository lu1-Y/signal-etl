"""Reading heterogeneous exports and normalising them into an analysis frame."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from signal_etl.cleaning import clean
from signal_etl.config import CleaningConfig, PipelineConfig
from signal_etl.errors import LoadError, SchemaError
from signal_etl.loader import discover_files, load_waveform, read_table, sniff_delimiter


# --------------------------------------------------------------------------
# table reading
# --------------------------------------------------------------------------
def test_sniff_delimiter_picks_the_most_frequent_separator():
    assert sniff_delimiter("a;b;c\n1;2;3") == ";"
    assert sniff_delimiter("a\tb\tc") == "\t"
    assert sniff_delimiter("a|b|c") == "|"
    assert sniff_delimiter("single-column") == ","


def test_read_table_handles_semicolon_and_comments(tmp_path: Path):
    path = tmp_path / "semi.csv"
    path.write_text(
        "# exported by LabView\n# channel: accel\ntime;accel_x\n0;0.5\n0.001;0.6\n",
        encoding="utf-8",
    )
    frame, delimiter, _encoding = read_table(path)
    assert delimiter == ";"
    assert list(frame.columns) == ["time", "accel_x"]
    assert len(frame) == 2


def test_read_table_decodes_utf8_bom_and_gbk(tmp_path: Path):
    bom = tmp_path / "bom.csv"
    bom.write_bytes("time,备注\n0,1\n0.001,2\n".encode("utf-8-sig"))
    frame, _, encoding = read_table(bom)
    assert encoding == "utf-8-sig"
    assert "备注" in frame.columns

    gbk = tmp_path / "gbk.csv"
    gbk.write_bytes("time,通道\n0,1\n0.001,2\n".encode("gbk"))
    frame_gbk, _, encoding_gbk = read_table(gbk)
    assert encoding_gbk == "gbk"
    assert "通道" in frame_gbk.columns


def test_read_table_rejects_empty_and_single_column_files(tmp_path: Path):
    empty = tmp_path / "empty.csv"
    empty.write_text("   \n", encoding="utf-8")
    with pytest.raises(LoadError, match="empty"):
        read_table(empty)

    comments_only = tmp_path / "comments.csv"
    comments_only.write_text("# nothing here\n", encoding="utf-8")
    with pytest.raises(LoadError, match="only comments"):
        read_table(comments_only)

    one_column = tmp_path / "one.csv"
    one_column.write_text("value\n1\n2\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="at least two columns"):
        read_table(one_column)

    with pytest.raises(LoadError, match="file not found"):
        read_table(tmp_path / "absent.csv")


def test_headerless_file_gets_synthetic_column_names(tmp_path: Path):
    path = tmp_path / "dump.dat"
    rows = [f"{i * 0.001:.6f}\t{math.sin(i * 0.05):.6f}" for i in range(50)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    frame, delimiter, _ = read_table(path)
    assert delimiter == "\t"
    assert list(frame.columns) == ["ch0", "ch1"]


def test_non_numeric_payload_is_rejected_loudly(tmp_path: Path):
    path = tmp_path / "fault.csv"
    lines = [f"{i * 0.001:.3f},SENSOR_FAULT" for i in range(50)]
    path.write_text("time,accel_x\n" + "\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="no usable numeric channel column"):
        load_waveform(path, PipelineConfig())


# --------------------------------------------------------------------------
# time base handling
# --------------------------------------------------------------------------
def test_epoch_millisecond_clock_becomes_seconds_from_zero(tmp_path: Path):
    path = tmp_path / "epoch.csv"
    epoch_ms = 1_769_000_000_000.0
    lines = [f"{epoch_ms + i * 0.5:.3f},{math.sin(i * 0.05):.6f}" for i in range(200)]
    path.write_text("time_ms,accel_x\n" + "\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_waveform(path, PipelineConfig())
    assert loaded.time_source == "column"
    assert loaded.data["time"].iloc[0] == pytest.approx(0.0)
    assert loaded.sample_rate == pytest.approx(2000.0, rel=1e-6)


def test_duplicate_timestamps_do_not_disqualify_the_clock(tmp_path: Path):
    """Regression: a repeated block used to make the loader synthesise a clock.

    The fallback rate (1000 Hz) then silently replaced the real one (2000 Hz)
    and the duplicates survived into the filtered output, shifting its phase.
    """
    path = tmp_path / "dup.csv"
    rows = [
        f"{i * 0.0005:.6f},{math.sin(2 * math.pi * 32 * i * 0.0005):.6f}" for i in range(1, 61)
    ]
    # The logger flushed one contiguous block twice, so the repeats arrive late.
    lines = ["time,accel_x", *rows[:22], *rows[19:22], *rows[22:]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_waveform(path, PipelineConfig())
    assert loaded.time_source == "column"
    assert loaded.sample_rate == pytest.approx(2000.0, rel=1e-6)
    assert any("repeats 3 timestamp" in warning for warning in loaded.warnings)
    assert any("runs backwards" in warning for warning in loaded.warnings)

    cleaned = clean(loaded, CleaningConfig())
    assert cleaned.stats.rows_in == 63
    assert cleaned.stats.duplicate_timestamps == 3
    assert cleaned.stats.rows_out == 60
    assert cleaned.sample_rate == pytest.approx(2000.0, rel=1e-6)


def test_unusable_time_column_falls_back_to_the_sample_rate(tmp_path: Path):
    path = tmp_path / "flat_time.csv"
    lines = ["time,accel_x"] + [f"0.0,{math.sin(i * 0.05):.6f}" for i in range(40)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_waveform(path, PipelineConfig(fallback_sample_rate=500.0))
    assert loaded.time_source == "synthesised"
    assert loaded.sample_rate == pytest.approx(500.0)
    assert any("unusable" in warning for warning in loaded.warnings)
    assert loaded.data["time"].iloc[1] == pytest.approx(1 / 500.0)


def test_configured_time_and_value_columns_are_honoured(tmp_path: Path):
    path = tmp_path / "named.csv"
    lines = ["clock,vibration,temperature"]
    for i in range(60):
        t = i * 0.001
        lines.append(f"{t:.6f},{math.sin(2 * math.pi * 20 * t):.6f},{21.0 + 0.1 * i:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_waveform(path, PipelineConfig(time_column="clock", value_columns=("temperature",)))
    assert loaded.value_columns == ("temperature",)
    assert list(loaded.data.columns) == ["time", "temperature"]

    both = load_waveform(path, PipelineConfig())
    assert both.value_columns == ("vibration", "temperature")

    with pytest.raises(SchemaError, match="not present in the file"):
        load_waveform(path, PipelineConfig(time_column="absent"))
    with pytest.raises(SchemaError, match="missing configured value column"):
        load_waveform(path, PipelineConfig(value_columns=("absent",)))


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------
def test_discover_files_skips_underscore_and_hidden_entries(tmp_path: Path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "_truth").mkdir()
    (tmp_path / ".scratch").mkdir()
    (tmp_path / "raw" / "a.csv").write_text("time,x\n0,1\n", encoding="utf-8")
    (tmp_path / "raw" / "b.tsv").write_text("time\tx\n0\t1\n", encoding="utf-8")
    (tmp_path / "raw" / "notes.md").write_text("ignore me", encoding="utf-8")
    (tmp_path / "_truth" / "reference.csv").write_text("time,x\n0,1\n", encoding="utf-8")
    (tmp_path / ".scratch" / "tmp.csv").write_text("time,x\n0,1\n", encoding="utf-8")

    found = [item.name for item in discover_files(tmp_path)]
    assert found == ["a.csv", "b.tsv"]

    single = discover_files(tmp_path / "raw" / "a.csv")
    assert len(single) == 1
    with pytest.raises(LoadError, match="does not exist"):
        discover_files(tmp_path / "absent")


# --------------------------------------------------------------------------
# cleaning
# --------------------------------------------------------------------------
def test_missing_values_are_interpolated_on_the_time_axis(tmp_path: Path):
    path = tmp_path / "gaps.csv"
    lines = ["time,accel_x"]
    for i in range(100):
        t = i * 0.001
        value = "" if 40 <= i < 44 else f"{math.sin(2 * math.pi * 10 * t):.6f}"
        lines.append(f"{t:.6f},{value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleaned = clean(load_waveform(path, PipelineConfig()), CleaningConfig(max_gap_samples=8))
    assert cleaned.stats.missing_values == 4
    assert cleaned.stats.filled_values == 4
    assert cleaned.stats.longest_gap == 4
    assert cleaned.stats.long_gaps == 0
    assert not cleaned.data["accel_x"].isna().any()
    # Index-based interpolation, so the fill follows the time axis exactly.
    left = math.sin(2 * math.pi * 10 * 0.039)
    right = math.sin(2 * math.pi * 10 * 0.044)
    expected = left + (0.042 - 0.039) / (0.044 - 0.039) * (right - left)
    assert float(cleaned.data["accel_x"].iloc[42]) == pytest.approx(expected, abs=1e-5)


def test_long_gaps_are_flagged_as_synthetic(tmp_path: Path):
    path = tmp_path / "outage.csv"
    lines = ["time,accel_x"]
    for i in range(200):
        t = i * 0.001
        value = "" if 80 <= i < 140 else f"{math.sin(2 * math.pi * 10 * t):.6f}"
        lines.append(f"{t:.6f},{value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleaned = clean(load_waveform(path, PipelineConfig()), CleaningConfig(max_gap_samples=32))
    assert cleaned.stats.longest_gap == 60
    assert cleaned.stats.long_gaps == 1
    assert any("synthetic" in warning for warning in cleaned.stats.warnings)


def test_missing_strategies_drop_ffill_and_zero(tmp_path: Path):
    path = tmp_path / "nan.csv"
    lines = ["time,accel_x"]
    for i in range(50):
        value = "" if i == 25 else f"{i * 0.1:.6f}"
        lines.append(f"{i * 0.001:.6f},{value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded = load_waveform(path, PipelineConfig())

    dropped = clean(loaded, CleaningConfig(missing_strategy="drop"))
    assert dropped.stats.dropped_rows == 1
    # The hole left by the dropped row breaks the sample grid, so the cleaner
    # re-grids; the audit trail keeps both facts visible.
    assert dropped.stats.resampled is True
    assert not dropped.data["accel_x"].isna().any()

    forward = clean(loaded, CleaningConfig(missing_strategy="ffill"))
    assert forward.data["accel_x"].iloc[25] == pytest.approx(2.4)

    zeroed = clean(loaded, CleaningConfig(missing_strategy="zero"))
    assert zeroed.data["accel_x"].iloc[25] == pytest.approx(0.0)


def test_impulse_spikes_are_repaired_to_a_local_median(tmp_path: Path):
    path = tmp_path / "spikes.csv"
    rng = np.random.default_rng(11)
    count = 500
    times = np.arange(count) / 1000.0
    values = np.sin(2 * np.pi * 20 * times) + rng.normal(0.0, 0.05, count)
    values[[50, 200, 350]] += 12.0
    lines = ["time,accel_x"] + [f"{t:.6f},{v:.6f}" for t, v in zip(times, values, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleaned = clean(load_waveform(path, PipelineConfig()), CleaningConfig())
    assert cleaned.stats.outliers_repaired >= 3
    assert float(np.max(np.abs(cleaned.data["accel_x"]))) < 3.0


def test_outlier_repair_can_be_disabled(tmp_path: Path):
    path = tmp_path / "spikes2.csv"
    count = 200
    times = np.arange(count) / 1000.0
    values = np.sin(2 * np.pi * 20 * times)
    values[100] += 12.0
    lines = ["time,accel_x"] + [f"{t:.6f},{v:.6f}" for t, v in zip(times, values, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleaned = clean(load_waveform(path, PipelineConfig()), CleaningConfig(outlier_method="none"))
    assert cleaned.stats.outliers_repaired == 0
    assert float(np.max(cleaned.data["accel_x"])) > 10.0


def test_jittered_clock_is_resampled_onto_a_uniform_grid(tmp_path: Path):
    path = tmp_path / "jitter.csv"
    rng = np.random.default_rng(3)
    count = 400
    nominal = np.arange(count) / 1000.0
    jittered = np.maximum.accumulate(nominal + rng.normal(0.0, 0.3 / 1000.0, count))
    values = np.sin(2 * np.pi * 20 * nominal)
    lines = ["time,accel_x"] + [f"{t:.9f},{v:.6f}" for t, v in zip(jittered, values, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cleaned = clean(load_waveform(path, PipelineConfig()), CleaningConfig())
    assert cleaned.stats.resampled is True
    assert cleaned.stats.uniform_before is False
    steps = np.diff(cleaned.data["time"].to_numpy())
    assert steps.std() < 1e-9
    assert any("irregular" in warning for warning in cleaned.stats.warnings)


def test_target_sample_rate_decimates_with_anti_aliasing(tmp_path: Path, sine_writer):
    path = sine_writer(tmp_path / "decimate.csv", sample_rate=1000.0, seconds=1.0, freq=20.0)
    cleaned = clean(
        load_waveform(path, PipelineConfig()), CleaningConfig(target_sample_rate=500.0)
    )
    assert cleaned.sample_rate == pytest.approx(500.0)
    assert cleaned.stats.resampled is True
    assert 480 <= cleaned.stats.rows_out <= 501
    # The 20 Hz tone survives decimation to 500 Hz; it is well inside the band.
    assert float(np.std(cleaned.data["accel_x"])) > 0.5


def test_detrend_removes_a_linear_ramp(tmp_path: Path):
    path = tmp_path / "ramp.csv"
    count = 300
    times = np.arange(count) / 1000.0
    values = 5.0 * times + np.sin(2 * np.pi * 20 * times)
    lines = ["time,accel_x"] + [f"{t:.6f},{v:.6f}" for t, v in zip(times, values, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    kept = clean(load_waveform(path, PipelineConfig()), CleaningConfig(detrend="none"))
    removed = clean(load_waveform(path, PipelineConfig()), CleaningConfig(detrend="linear"))
    assert removed.stats.detrended is True
    assert abs(float(np.mean(removed.data["accel_x"]))) < 0.05
    assert abs(float(np.mean(kept.data["accel_x"]))) > 0.5


def test_cleaning_rejects_files_that_collapse_to_nothing(tmp_path: Path):
    path = tmp_path / "tiny.csv"
    path.write_text("time,accel_x\n0,1\n0.001,2\n0.002,3\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="usable sample"):
        load_waveform(path, PipelineConfig())

    mostly_nan = tmp_path / "mostly_nan.csv"
    lines = ["time,accel_x"]
    for i in range(40):
        # Only two of the forty rows carry a value, so dropping NaNs leaves
        # too little signal to filter.
        value = "" if i % 20 else f"{i * 0.1:.6f}"
        lines.append(f"{i * 0.001:.6f},{value}")
    mostly_nan.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LoadError, match="row\\(s\\) left after cleaning"):
        clean(
            load_waveform(mostly_nan, PipelineConfig()),
            CleaningConfig(missing_strategy="drop"),
        )
