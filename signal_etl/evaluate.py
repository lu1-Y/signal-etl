"""Score pipeline output against the synthetic ground truth.

The production metrics in :mod:`signal_etl.metrics` are estimates that need no
reference signal.  This module checks how good those estimates actually are by
running the same numbers against the clean waveforms stored with the generated
dataset, which turns "the filter looked better" into a measurable error bar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import compare_with_truth, estimate_snr_db
from .report import SERIES_DIRNAME
from .sample_data import Dataset


@dataclass(frozen=True)
class EvaluationResult:
    table: pd.DataFrame
    summary: Dict[str, float]
    missing: Tuple[str, ...]
    status_mismatches: Tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing and not self.status_mismatches


def _read_series(path: Path) -> Optional[pd.DataFrame]:
    if not path.is_file():
        return None
    try:
        frame = pd.read_csv(path)
    except (ValueError, pd.errors.ParserError):
        return None
    return frame if "time" in frame.columns else None


def _mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def evaluate_dataset(
    dataset: Dataset,
    processed_dir: Path | str,
    *,
    series_dirname: str = SERIES_DIRNAME,
    actual_status: Optional[Dict[str, str]] = None,
) -> EvaluationResult:
    """Compare every expected-to-succeed record with its clean reference."""
    base = Path(processed_dir)
    rows: List[Dict[str, float | str]] = []
    missing: List[str] = []
    mismatches: List[str] = []

    for entry in dataset.entries:
        if actual_status is not None:
            observed = actual_status.get(entry.stem, "missing")
            if observed != entry.expected_status:
                mismatches.append(f"{entry.stem}: expected {entry.expected_status}, got {observed}")

        if entry.expected_status != "ok" or not entry.truth_path:
            continue
        truth = dataset.truth_for(entry)
        if truth is None:
            missing.append(f"{entry.stem}: truth file unavailable")
            continue
        truth_time, truth_channels = truth

        series_path = base / series_dirname / f"{Path(entry.raw_path).stem}.csv"
        frame = _read_series(series_path)
        if frame is None:
            missing.append(f"{entry.stem}: no processed series at {series_path.name}")
            continue

        est_time = frame["time"].to_numpy(dtype=np.float64)
        for channel in entry.channels:
            raw_column = f"{channel}_raw"
            clean_column = f"{channel}_denoised"
            if raw_column not in frame or clean_column not in frame:
                missing.append(f"{entry.stem}/{channel}: series column missing")
                continue
            if channel not in truth_channels:
                missing.append(f"{entry.stem}/{channel}: truth column missing")
                continue

            raw = frame[raw_column].to_numpy(dtype=np.float64)
            denoised = frame[clean_column].to_numpy(dtype=np.float64)
            truth_values = truth_channels[channel]
            scored = compare_with_truth(
                truth_time,
                truth_values,
                est_time,
                denoised,
                raw_values=raw,
                raw_time=est_time,
            )
            true_input_snr = float(entry.true_snr_db.get(channel, float("nan")))
            estimated_input_snr = estimate_snr_db(raw)
            # Same estimator on both sides, so the before/after pair in the
            # manifest is an apples-to-apples comparison rather than two
            # different definitions of "SNR" placed next to each other.
            estimated_output_snr = estimate_snr_db(denoised)
            rows.append(
                {
                    "file": Path(entry.raw_path).name,
                    "channel": channel,
                    "snr_in_true_db": true_input_snr,
                    "snr_in_est_db": estimated_input_snr,
                    "snr_in_err_db": estimated_input_snr - true_input_snr,
                    "rmse_before": scored["rmse_before"],
                    "rmse_after": scored["rmse_after"],
                    "rmse_reduction_pct": scored["rmse_reduction_pct"],
                    "corr_before": scored["corr_before"],
                    "corr_after": scored["corr_after"],
                    "snr_out_true_db": scored["true_snr_db"],
                    "snr_out_est_db": estimated_output_snr,
                    "snr_out_err_db": estimated_output_snr - scored["true_snr_db"],
                }
            )

    table = pd.DataFrame(rows)
    summary: Dict[str, float] = {
        "channels_evaluated": float(len(table)),
        "mean_rmse_before": _mean([float(v) for v in table.get("rmse_before", [])]),
        "mean_rmse_after": _mean([float(v) for v in table.get("rmse_after", [])]),
        "mean_rmse_reduction_pct": _mean([float(v) for v in table.get("rmse_reduction_pct", [])]),
        "min_rmse_reduction_pct": float(np.min(table["rmse_reduction_pct"]))
        if not table.empty
        else 0.0,
        "mean_corr_after": _mean([float(v) for v in table.get("corr_after", [])]),
        "mean_abs_snr_in_err_db": float(np.mean(np.abs(table["snr_in_err_db"])))
        if not table.empty
        else 0.0,
        "mean_abs_snr_out_err_db": float(np.mean(np.abs(table["snr_out_err_db"])))
        if not table.empty
        else 0.0,
        # Signed, so the direction of the error is visible: the diff-based
        # estimator assumes white noise, and the residual left behind by a
        # low-pass is band-limited, which makes the output figure optimistic.
        "snr_out_bias_db": float(np.mean(table["snr_out_err_db"])) if not table.empty else 0.0,
        "snr_in_bias_db": float(np.mean(table["snr_in_err_db"])) if not table.empty else 0.0,
    }
    return EvaluationResult(
        table=table,
        summary=summary,
        missing=tuple(missing),
        status_mismatches=tuple(mismatches),
    )
