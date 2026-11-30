"""Tests for the command line interface."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from signal_etl._version import __version__
from signal_etl.cli import (
    EXIT_OK,
    EXIT_STRICT_FAILURE,
    EXIT_USAGE,
    build_config,
    build_parser,
    main,
)
from signal_etl.config import PipelineConfig
from signal_etl.filters import available_filters
from signal_etl.sample_data import Dataset


def parse(argv: list):
    return build_parser().parse_args(argv)


# --------------------------------------------------------------------------
# parser plumbing
# --------------------------------------------------------------------------
def test_parser_names_the_program() -> None:
    assert build_parser().prog == "signal-etl"


def test_version_flag_exits_cleanly(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == EXIT_OK
    assert __version__ in capsys.readouterr().out


def test_missing_subcommand_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == EXIT_USAGE


def test_run_requires_input_and_output() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["run"])
    assert excinfo.value.code == EXIT_USAGE


def test_every_subcommand_has_a_handler() -> None:
    for command in ("run", "demo", "evaluate", "show-config", "filters"):
        argv = {"evaluate": ["evaluate", "--dataset", "a", "--processed", "b"]}.get(
            command, [command]
        )
        if command == "run":
            argv = ["run", "--input", "a", "--output", "b"]
        assert callable(parse(argv).handler), command


# --------------------------------------------------------------------------
# filters listing
# --------------------------------------------------------------------------
def test_filters_command_lists_every_stage(capsys) -> None:
    assert main(["filters"]) == EXIT_OK
    out = capsys.readouterr().out
    assert f"signal-etl {__version__}" in out
    for name in available_filters():
        assert name in out


# --------------------------------------------------------------------------
# show-config and the override layering
# --------------------------------------------------------------------------
def test_show_config_prints_the_default_chain(capsys) -> None:
    assert main(["show-config"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert [spec["name"] for spec in payload["filters"]] == [
        "median",
        "notch",
        "butter_lowpass",
        "savgol",
    ]
    assert payload["cleaning"]["missing_strategy"] == "interpolate"


def test_lowpass_override_reaches_the_config(capsys) -> None:
    assert main(["show-config", "--lowpass-hz", "80"]) == EXIT_OK
    shown = json.loads(capsys.readouterr().out)
    lowpass = next(spec for spec in shown["filters"] if spec["name"] == "butter_lowpass")
    assert lowpass["cutoff"] == 80.0
    assert lowpass["order"] == 4  # untouched parameters survive the override


def test_notch_override_replaces_the_frequency(capsys) -> None:
    assert main(["show-config", "--notch-hz", "60"]) == EXIT_OK
    shown = json.loads(capsys.readouterr().out)
    notch = next(spec for spec in shown["filters"] if spec["name"] == "notch")
    assert notch["freq"] == 60.0


def test_notch_zero_removes_the_mains_stage(capsys) -> None:
    assert main(["show-config", "--notch-hz", "0"]) == EXIT_OK
    shown = json.loads(capsys.readouterr().out)
    assert "notch" not in [spec["name"] for spec in shown["filters"]]


def test_report_flags_are_layered_onto_the_config(capsys) -> None:
    assert main(
        ["show-config", "--formats", "csv,json", "--excel", "--no-series", "--plots"]
    ) == EXIT_OK
    shown = json.loads(capsys.readouterr().out)
    assert shown["report"]["formats"] == ["csv", "json", "excel"]
    assert shown["report"]["save_series"] is False
    assert shown["report"]["plots"] is True


def test_column_and_parallelism_overrides(capsys) -> None:
    assert main(
        [
            "show-config",
            "--time-column",
            "t",
            "--value-columns",
            "a",
            "b",
            "--sample-rate",
            "500",
            "--jobs",
            "3",
        ]
    ) == EXIT_OK
    shown = json.loads(capsys.readouterr().out)
    assert shown["time_column"] == "t"
    assert shown["value_columns"] == ["a", "b"]
    assert shown["fallback_sample_rate"] == 500.0
    assert shown["jobs"] == 3


def test_config_file_is_loaded_then_overridden(tmp_path: Path, capsys) -> None:
    source = tmp_path / "job.json"
    source.write_text(
        json.dumps(
            {
                "time_column": "clock",
                "filters": [{"name": "butter_lowpass", "cutoff": 300.0, "order": 2}],
            }
        ),
        encoding="utf-8",
    )
    assert main(["show-config", "--config", str(source), "--lowpass-hz", "120"]) == EXIT_OK
    shown = json.loads(capsys.readouterr().out)
    assert shown["time_column"] == "clock"
    assert shown["filters"] == [{"name": "butter_lowpass", "cutoff": 120.0, "order": 2}]


def test_build_config_with_no_overrides_returns_the_default() -> None:
    args = parse(["show-config"])
    assert build_config(args) == PipelineConfig()


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def test_run_over_a_directory_writes_the_report(dataset: Dataset, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    code = main(["run", "--input", str(dataset.root), "--output", str(out)])
    captured = capsys.readouterr()

    assert code == EXIT_OK
    assert (out / "manifest.csv").is_file()
    assert (out / "report.md").is_file()
    assert (out / "report.json").is_file()
    assert len(list((out / "series").glob("*.csv"))) == 10
    assert "files: 12 total, 10 ok, 2 failed" in captured.out
    assert "--- summary" in captured.out


def test_run_reports_progress_per_file(dataset: Dataset, tmp_path: Path, capsys) -> None:
    main(["run", "--input", str(dataset.root / "raw"), "--output", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert "[  1/12]" in out
    assert "FAIL" in out and "ok  " in out


def test_quiet_run_prints_nothing_but_still_writes(dataset: Dataset, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    code = main(["run", "--input", str(dataset.root), "--output", str(out), "--quiet"])
    assert code == EXIT_OK
    assert capsys.readouterr().out == ""
    assert (out / "manifest.csv").is_file()


def test_strict_flag_turns_failures_into_a_nonzero_exit(
    dataset: Dataset, tmp_path: Path, capsys
) -> None:
    code = main(
        ["run", "--input", str(dataset.root), "--output", str(tmp_path / "out"), "--strict"]
    )
    assert code == EXIT_STRICT_FAILURE
    capsys.readouterr()


def test_strict_flag_stays_quiet_when_everything_succeeds(tmp_path: Path, capsys) -> None:
    source = tmp_path / "in"
    source.mkdir()
    times = pd.Series(range(400), dtype=float) / 400.0
    pd.DataFrame(
        {"time": times, "accel_x": pd.Series(range(400), dtype=float) / 400.0}
    ).to_csv(source / "clean.csv", index=False)
    code = main(
        ["run", "--input", str(source), "--output", str(tmp_path / "out"), "--strict"]
    )
    assert code == EXIT_OK


def test_run_on_a_missing_input_is_a_usage_error(tmp_path: Path, capsys) -> None:
    code = main(
        ["run", "--input", str(tmp_path / "nope"), "--output", str(tmp_path / "out")]
    )
    assert code == EXIT_USAGE
    assert "error:" in capsys.readouterr().err


def test_run_on_an_empty_directory_is_a_usage_error(tmp_path: Path, capsys) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    code = main(["run", "--input", str(empty), "--output", str(tmp_path / "out")])
    assert code == EXIT_USAGE
    assert "no CSV/TSV/TXT/DAT inputs" in capsys.readouterr().err


def test_run_accepts_a_single_file(path_for, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    code = main(["run", "--input", str(path_for("vib_02_mains_hum")), "--output", str(out)])
    assert code == EXIT_OK
    assert len(pd.read_csv(out / "manifest.csv")) == 1


def test_run_honours_jobs(tmp_path: Path, dataset: Dataset, capsys) -> None:
    out = tmp_path / "out"
    code = main(
        ["run", "--input", str(dataset.root / "raw"), "--output", str(out), "--jobs", "3", "--quiet"]
    )
    assert code == EXIT_OK
    assert len(pd.read_csv(out / "manifest.csv")) == 12


# --------------------------------------------------------------------------
# demo and evaluate
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One quiet end-to-end demo run shared by the demo and evaluate tests."""
    workdir = tmp_path_factory.mktemp("demo") / "workdir"
    assert main(["demo", "--workdir", str(workdir), "--duration", "0.25", "--quiet"]) == EXIT_OK
    return workdir


def test_demo_runs_end_to_end(demo: Path) -> None:
    dataset = Dataset.load(demo / "dataset")
    assert len(dataset.entries) == 12
    out = demo / "output"
    for name in (
        "manifest.csv",
        "features.csv",
        "filter_stages.csv",
        "report.md",
        "report.json",
        "evaluation.csv",
    ):
        assert (out / name).is_file(), name


def test_demo_prints_a_self_check(tmp_path: Path, capsys) -> None:
    workdir = tmp_path / "demo"
    assert main(["demo", "--workdir", str(workdir), "--duration", "0.25"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "self-check" in out
    assert "12 records, 2 designed to fail" in out
    assert "0 status mismatch(es)" in out
    assert "evaluation against ground truth" in out


def test_demo_creates_plots_by_default(demo: Path) -> None:
    plots = list((demo / "output" / "plots").glob("*.png"))
    assert len(plots) >= 2
    assert (demo / "output" / "plots" / "batch_summary.png").is_file()


def test_evaluate_rescores_an_existing_output(demo: Path, capsys) -> None:
    code = main(
        [
            "evaluate",
            "--dataset",
            str(demo / "dataset"),
            "--processed",
            str(demo / "output"),
        ]
    )
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "channels scored: 12" in captured.out
    assert (demo / "output" / "evaluation.csv").is_file()


def test_evaluate_on_a_missing_dataset_is_a_usage_error(tmp_path: Path, capsys) -> None:
    code = main(
        ["evaluate", "--dataset", str(tmp_path / "nope"), "--processed", str(tmp_path)]
    )
    assert code == EXIT_USAGE
    assert "run 'signal-etl demo' first" in capsys.readouterr().err


def test_evaluate_reports_missing_series_as_a_failure(demo: Path, tmp_path: Path, capsys) -> None:
    """Copy the output, delete its series, and confirm the scorer notices."""
    target = tmp_path / "output"
    shutil.copytree(demo / "output", target, ignore=shutil.ignore_patterns("plots"))
    for series in (target / "series").glob("*.csv"):
        series.unlink()
    code = main(
        ["evaluate", "--dataset", str(demo / "dataset"), "--processed", str(target)]
    )
    assert code == EXIT_STRICT_FAILURE
    assert "not scored:" in capsys.readouterr().out


def test_evaluation_csv_has_one_row_per_scored_channel(demo: Path) -> None:
    table = pd.read_csv(demo / "output" / "evaluation.csv")
    assert len(table) == 12
    assert table["rmse_reduction_pct"].notna().all()
    assert table["snr_in_true_db"].notna().all()
