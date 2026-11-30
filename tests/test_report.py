"""Tests for :mod:`signal_etl.report`."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signal_etl.config import FilterSpec, PipelineConfig, ReportConfig
from signal_etl.pipeline import process_file, run_batch
from signal_etl.report import (
    MANIFEST_COLUMNS,
    PLOT_DIRNAME,
    SERIES_DIRNAME,
    _finite,
    build_json_report,
    build_markdown_report,
    markdown_table,
    write_outputs,
    write_series,
)

STAMP = datetime(2026, 1, 30, 9, 15, 0)


@pytest.fixture(scope="module")
def config() -> PipelineConfig:
    return PipelineConfig()


# --------------------------------------------------------------------------
# markdown table rendering
# --------------------------------------------------------------------------
def test_markdown_table_of_an_empty_frame() -> None:
    assert markdown_table(pd.DataFrame()) == "_no rows_"


def test_markdown_table_renders_headers_and_rows() -> None:
    frame = pd.DataFrame({"file": ["a.csv", "b.csv"], "snr": [1.23456, -2.0]})
    text = markdown_table(frame)
    lines = text.splitlines()
    assert lines[0] == "| file | snr |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| a.csv | 1.235 |"
    assert lines[3] == "| b.csv | -2 |"


def test_markdown_table_escapes_pipes_and_newlines() -> None:
    frame = pd.DataFrame({"reason": ["bad|value", "two\nlines"]})
    text = markdown_table(frame)
    assert r"bad\|value" in text
    assert "two lines" in text
    # Every body row must still have exactly one leading and trailing pipe.
    assert text.splitlines()[-1].count("|") == 2


def test_markdown_table_truncates_and_reports_the_truncation() -> None:
    frame = pd.DataFrame({"index": list(range(10))})
    text = markdown_table(frame, max_rows=3)
    body = [line for line in text.splitlines() if line.startswith("| ")][2:]
    assert len(body) == 3
    assert "_showing 3 of 10 rows_" in text


def test_markdown_table_honours_a_column_subset_and_order() -> None:
    frame = pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]})
    text = markdown_table(frame, columns=["c", "a"])
    assert text.splitlines()[0] == "| c | a |"
    assert "b" not in text


def test_markdown_table_renders_none_as_blank() -> None:
    frame = pd.DataFrame({"error": [None, "boom"]}, dtype=object)
    lines = markdown_table(frame).splitlines()
    assert lines[2] == "|  |"
    assert lines[3] == "| boom |"


# --------------------------------------------------------------------------
# JSON sanitising
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        (np.float64("nan"), None),
        (np.float32(1.5), 1.5),
        (np.int64(7), 7),
        (np.bool_(True), True),
        (True, True),
        (Path("a/b.csv"), str(Path("a/b.csv"))),
        (STAMP, STAMP.isoformat()),
        ({"a": float("nan"), "b": [1, float("inf")]}, {"a": None, "b": [1, None]}),
        ((1, 2), [1, 2]),
        ("text", "text"),
    ],
)
def test_finite_replaces_non_finite_values(value, expected) -> None:
    assert _finite(value) == expected


def test_json_report_is_serialisable_under_strict_json(batch, config) -> None:
    payload = build_json_report(batch, config, generated_at=STAMP)
    text = json.dumps(payload, allow_nan=False)
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == payload


def test_json_report_carries_summary_config_and_every_file(batch, config) -> None:
    payload = build_json_report(batch, config, generated_at=STAMP)
    assert payload["generated_at"] == STAMP.isoformat(timespec="seconds")
    assert payload["summary"]["files_total"] == 12
    assert len(payload["files"]) == 12
    assert payload["config"]["filters"][0]["name"] == "median"
    assert set(payload["summary"]) == set(batch.summary())


# --------------------------------------------------------------------------
# markdown report
# --------------------------------------------------------------------------
def test_markdown_report_contains_every_section(batch, config) -> None:
    text = build_markdown_report(batch, config, generated_at=STAMP)
    assert text.startswith("# Signal ETL batch report")
    for heading in (
        "## Run summary",
        "## Files",
        "## Failures",
        "## Data quality warnings",
        "## Contribution per filter stage",
        "## Configuration",
    ):
        assert heading in text, heading
    assert "Generated at 2026-01-30 09:15:00" in text
    assert text.endswith("\n")


def test_markdown_report_lists_failures_with_their_reason(batch, config) -> None:
    text = build_markdown_report(batch, config)
    assert "vib_11_corrupt_log.csv" in text
    assert "no usable numeric channel column" in text


def test_markdown_report_includes_the_filter_chain_and_cleaning_rules(config) -> None:
    batch = run_batch([], config)
    text = build_markdown_report(batch, config)
    assert "| 1 | `median` | window=5 |" in text
    assert "missing values: `interpolate`" in text
    assert "_no rows_" in text


def test_markdown_report_appends_extra_sections(batch, config) -> None:
    text = build_markdown_report(batch, config, extra_sections=["## Notes", "", "- hello"])
    assert text.index("## Notes") > text.index("## Configuration")


def test_markdown_report_surfaces_batch_level_warnings(batch, config) -> None:
    forced = replace(batch, warnings=batch.warnings + ("parallel execution fell back",))
    assert "**Warning:** parallel execution fell back" in build_markdown_report(forced, config)


def test_manifest_columns_are_a_subset_of_the_manifest(batch) -> None:
    assert set(MANIFEST_COLUMNS) <= set(batch.manifest.columns)


# --------------------------------------------------------------------------
# series output
# --------------------------------------------------------------------------
def test_write_series_round_trips_the_raw_and_denoised_columns(batch, tmp_path: Path) -> None:
    result = next(item for item in batch.results if item.ok)
    target = write_series(result, tmp_path / SERIES_DIRNAME)
    assert target is not None and target.is_file()
    frame = pd.read_csv(target)
    assert list(frame.columns)[0] == "time"
    assert any(column.endswith("_raw") for column in frame.columns)
    assert any(column.endswith("_denoised") for column in frame.columns)
    assert frame.notna().all().all()


def test_write_series_skips_failed_files(batch, tmp_path: Path) -> None:
    failed = next(item for item in batch.results if not item.ok)
    assert write_series(failed, tmp_path / SERIES_DIRNAME) is None


# --------------------------------------------------------------------------
# write_outputs
# --------------------------------------------------------------------------
def test_write_outputs_produces_the_default_artefacts(batch, config, tmp_path: Path) -> None:
    written = write_outputs(batch, tmp_path / "out", config)
    for key in ("manifest", "features", "filter_stages", "report_md", "report_json", "series_dir"):
        assert key in written, key
        assert written[key].exists()
    assert len(list((tmp_path / "out" / SERIES_DIRNAME).glob("*.csv"))) == batch.ok_count


def test_manifest_csv_round_trips_with_one_row_per_input(batch, config, tmp_path: Path) -> None:
    written = write_outputs(batch, tmp_path / "out", config)
    frame = pd.read_csv(written["manifest"])
    assert len(frame) == 12
    assert list(frame["status"]).count("ok") == 10
    assert set(MANIFEST_COLUMNS) <= set(frame.columns)


def test_report_json_on_disk_is_strict_json(batch, config, tmp_path: Path) -> None:
    written = write_outputs(batch, tmp_path / "out", config)
    payload = json.loads(written["report_json"].read_text(encoding="utf-8"))
    assert payload["summary"]["files_ok"] == 10


def test_formats_are_respected(batch, tmp_path: Path) -> None:
    config = replace(PipelineConfig(), report=ReportConfig(formats=("csv",)))
    written = write_outputs(batch, tmp_path / "out", config)
    assert "report_md" not in written and "report_json" not in written
    assert not (tmp_path / "out" / "report.md").exists()


def test_excel_output_is_written_when_requested(batch, tmp_path: Path) -> None:
    config = replace(PipelineConfig(), report=ReportConfig(formats=("csv", "excel")))
    written = write_outputs(batch, tmp_path / "out", config)
    assert written["summary_xlsx"].is_file()
    sheets = pd.read_excel(written["summary_xlsx"], sheet_name=None)
    assert {"manifest", "features", "filter_stages", "summary"} <= set(sheets)
    assert len(sheets["manifest"]) == 12


def test_series_output_can_be_disabled(batch, tmp_path: Path) -> None:
    config = replace(PipelineConfig(), report=ReportConfig(save_series=False))
    written = write_outputs(batch, tmp_path / "out", config)
    assert "series_dir" not in written
    assert not (tmp_path / "out" / SERIES_DIRNAME).exists()


def test_extra_tables_are_written_alongside(batch, config, tmp_path: Path) -> None:
    extra = {"by_channel": batch.features[["file", "channel", "snr_gain_db"]]}
    written = write_outputs(batch, tmp_path / "out", config, extra_tables=extra)
    assert written["by_channel"].is_file()
    assert len(pd.read_csv(written["by_channel"])) == len(batch.features)


def test_empty_extra_tables_are_skipped(batch, config, tmp_path: Path) -> None:
    written = write_outputs(
        batch, tmp_path / "out", config, extra_tables={"nothing": pd.DataFrame()}
    )
    assert "nothing" not in written


def test_output_directory_is_created_on_demand(batch, config, tmp_path: Path) -> None:
    target = tmp_path / "nested" / "deeper" / "out"
    written = write_outputs(batch, target, config)
    assert written["manifest"].parent == target


def test_plots_are_rendered_when_requested(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    files = [tmp_path / f"tone_{index}.csv" for index in range(2)]
    for index, path in enumerate(files):
        times = np.arange(600, dtype=np.float64) / 1000.0
        values = np.sin(2 * np.pi * 30.0 * times) + 0.2 * np.sin(2 * np.pi * 400.0 * times + index)
        pd.DataFrame({"time": times, "accel_x": values}).to_csv(path, index=False)

    small = run_batch(files, PipelineConfig())
    written = write_outputs(small, tmp_path / "out", PipelineConfig(), plot=True)
    assert written["batch_summary_plot"].is_file()
    pngs = list((tmp_path / "out" / PLOT_DIRNAME).glob("*.png"))
    # One per successful file plus the batch summary.
    assert len(pngs) == small.ok_count + 1
    assert all(item.stat().st_size > 1000 for item in pngs)


def test_plot_budget_is_honoured(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    files = []
    for index in range(3):
        path = tmp_path / f"budget_{index}.csv"
        times = np.arange(400, dtype=np.float64) / 1000.0
        pd.DataFrame(
            {"time": times, "accel_x": np.sin(2 * np.pi * 25.0 * times) + index}
        ).to_csv(path, index=False)
        files.append(path)

    config = replace(PipelineConfig(), report=ReportConfig(max_plots=2))
    small = run_batch(files, config)
    write_outputs(small, tmp_path / "out", config, plot=True)
    per_file = [
        item for item in (tmp_path / "out" / PLOT_DIRNAME).glob("*.png")
        if item.name != "batch_summary.png"
    ]
    assert len(per_file) == 2


# --------------------------------------------------------------------------
# a hand-built result, so the report layer can be checked without a batch
# --------------------------------------------------------------------------
def test_failed_only_batch_still_writes_a_report(tmp_path: Path) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_text("time,accel_x\n0.0,FAULT\n", encoding="utf-8")
    small = run_batch([broken], PipelineConfig())
    assert small.failed_count == 1
    written = write_outputs(small, tmp_path / "out", PipelineConfig())
    text = written["report_md"].read_text(encoding="utf-8")
    assert "## Failures" in text
    assert "series_dir" not in written
    assert len(pd.read_csv(written["manifest"])) == 1


def test_process_file_frame_matches_the_written_series(tmp_path: Path, path_for) -> None:
    result = process_file(path_for("vib_02_mains_hum"))
    target = write_series(result, tmp_path / "series")
    frame = pd.read_csv(target)
    assert frame.shape == result.frame.shape
    assert np.allclose(
        frame["accel_x_denoised"].to_numpy(), result.frame["accel_x_denoised"].to_numpy(), atol=1e-5
    )


def test_filter_chain_of_the_report_config_matches_the_written_tables(batch, config) -> None:
    assert isinstance(config.filters[0], FilterSpec)
    assert set(batch.stages["filter"]) == {spec.name for spec in config.filters}
