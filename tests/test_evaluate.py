"""Tests for :mod:`signal_etl.evaluate`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from signal_etl.config import PipelineConfig
from signal_etl.evaluate import EvaluationResult, _read_series, evaluate_dataset
from signal_etl.report import SERIES_DIRNAME, write_outputs
from signal_etl.sample_data import Dataset

EXPECTED_COLUMNS = {
    "file",
    "channel",
    "snr_in_true_db",
    "snr_in_est_db",
    "snr_in_err_db",
    "rmse_before",
    "rmse_after",
    "rmse_reduction_pct",
    "corr_before",
    "corr_after",
    "snr_out_true_db",
    "snr_out_est_db",
    "snr_out_err_db",
}


@pytest.fixture(scope="module")
def processed(batch, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the shared batch once so every evaluate test reads real output."""
    out = tmp_path_factory.mktemp("processed")
    write_outputs(batch, out, PipelineConfig())
    return out


@pytest.fixture(scope="module")
def evaluation(dataset: Dataset, batch, processed: Path) -> EvaluationResult:
    actual = {item.path.stem: item.status for item in batch.results}
    return evaluate_dataset(dataset, processed, actual_status=actual)


# --------------------------------------------------------------------------
# the scored table
# --------------------------------------------------------------------------
def test_every_successful_channel_is_scored(evaluation: EvaluationResult) -> None:
    assert len(evaluation.table) == 12
    assert evaluation.summary["channels_evaluated"] == 12.0
    assert evaluation.missing == ()
    assert evaluation.status_mismatches == ()
    assert evaluation.ok


def test_table_carries_the_full_scoring_schema(evaluation: EvaluationResult) -> None:
    assert EXPECTED_COLUMNS <= set(evaluation.table.columns)


def test_table_contains_no_nan_after_the_dropout_fix(evaluation: EvaluationResult) -> None:
    """Dropout scenarios used to make the ground-truth SNR NaN."""
    assert int(evaluation.table.isna().sum().sum()) == 0
    numeric = evaluation.table.select_dtypes(include=[np.number])
    assert not numeric.empty
    assert np.isfinite(numeric.to_numpy(dtype=np.float64)).all()


def test_denoising_reduces_the_error_against_truth(evaluation: EvaluationResult) -> None:
    table = evaluation.table
    assert (table["rmse_after"] < table["rmse_before"]).all()
    assert table["rmse_reduction_pct"].min() > 0.0
    assert evaluation.summary["mean_rmse_reduction_pct"] > 30.0


def test_correlation_with_truth_improves_for_every_channel(evaluation: EvaluationResult) -> None:
    table = evaluation.table
    assert (table["corr_after"] > table["corr_before"]).all()
    assert evaluation.summary["mean_corr_after"] > 0.9


def test_true_input_snr_is_plausible_for_the_generated_noise_floors(evaluation: EvaluationResult) -> None:
    values = evaluation.table["snr_in_true_db"].to_numpy()
    assert ((values > -5.0) & (values < 20.0)).all()


def test_snr_estimator_is_calibrated_on_the_input(evaluation: EvaluationResult) -> None:
    # The reference-free estimator should track ground truth on a noisy record.
    assert abs(evaluation.summary["snr_in_bias_db"]) < 3.0
    assert evaluation.summary["mean_abs_snr_in_err_db"] < 3.0


def test_output_snr_is_documented_as_optimistic(evaluation: EvaluationResult) -> None:
    # A low-passed residual is band-limited, not white, so the estimator
    # over-reports. The sign is asserted so a regression flips this test.
    bias = evaluation.summary["snr_out_bias_db"]
    assert 0.0 < bias < 20.0
    assert bias > evaluation.summary["snr_in_bias_db"]


def test_summary_is_entirely_finite(evaluation: EvaluationResult) -> None:
    assert all(np.isfinite(value) for value in evaluation.summary.values())


# --------------------------------------------------------------------------
# mismatch and missing detection
# --------------------------------------------------------------------------
def test_status_mismatch_is_reported(dataset: Dataset, batch, processed: Path) -> None:
    actual = {item.path.stem: item.status for item in batch.results}
    actual["vib_11_corrupt_log"] = "ok"  # a file designed to fail now "succeeded"
    result = evaluate_dataset(dataset, processed, actual_status=actual)
    assert not result.ok
    assert len(result.status_mismatches) == 1
    assert "vib_11_corrupt_log" in result.status_mismatches[0]


def test_unexpected_failure_is_reported_as_a_mismatch(dataset: Dataset, batch, processed: Path) -> None:
    actual = {item.path.stem: item.status for item in batch.results}
    actual["vib_01_baseline"] = "failed"
    result = evaluate_dataset(dataset, processed, actual_status=actual)
    assert any("vib_01_baseline" in item for item in result.status_mismatches)


def test_records_without_a_processed_series_are_listed_as_missing(
    dataset: Dataset, tmp_path: Path
) -> None:
    result = evaluate_dataset(dataset, tmp_path)
    assert not result.ok
    assert result.table.empty
    assert len(result.missing) == 10  # one per expected-to-succeed record
    assert all("no processed series" in item for item in result.missing)


def test_missing_status_defaults_to_missing(dataset: Dataset, processed: Path) -> None:
    result = evaluate_dataset(dataset, processed, actual_status={})
    assert len(result.status_mismatches) == 12
    assert all("got missing" in item for item in result.status_mismatches)


def test_evaluate_works_without_an_actual_status_map(dataset: Dataset, processed: Path) -> None:
    result = evaluate_dataset(dataset, processed)
    assert result.missing == ()
    assert result.status_mismatches == ()
    assert len(result.table) == 12


# --------------------------------------------------------------------------
# series reading
# --------------------------------------------------------------------------
def test_read_series_rejects_a_table_without_a_time_column(tmp_path: Path) -> None:
    path = tmp_path / "no_time.csv"
    pd.DataFrame({"accel_x_raw": [1.0, 2.0]}).to_csv(path, index=False)
    assert _read_series(path) is None


def test_read_series_returns_none_for_a_missing_file(tmp_path: Path) -> None:
    assert _read_series(tmp_path / "absent.csv") is None


def test_series_directory_layout_is_what_evaluate_expects(dataset: Dataset, processed: Path) -> None:
    entry = next(item for item in dataset.entries if item.stem == "vib_02_mains_hum")
    expected = processed / SERIES_DIRNAME / f"{Path(entry.raw_path).stem}.csv"
    assert expected.is_file()


def test_a_custom_series_dirname_is_honoured(
    dataset: Dataset, batch, tmp_path: Path
) -> None:
    write_outputs(batch, tmp_path, PipelineConfig())
    (tmp_path / SERIES_DIRNAME).rename(tmp_path / "renamed")
    result = evaluate_dataset(dataset, tmp_path, series_dirname="renamed")
    assert len(result.table) == 12
    assert result.missing == ()
