"""Persist batch results: tidy tables for machines, a report for humans.

Everything a reviewer needs to trust the run lives here: what the pipeline was
configured to do, how many rows each file lost or gained, which files failed
and why, and which values were synthesised rather than measured.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ._version import __version__
from .config import PipelineConfig
from .pipeline import BatchResult, FileResult

SERIES_DIRNAME = "series"
PLOT_DIRNAME = "plots"

MANIFEST_COLUMNS = (
    "file",
    "status",
    "channels",
    "rows_in",
    "rows_out",
    "sample_rate_hz",
    "snr_raw_db",
    "snr_denoised_db",
    "snr_gain_db",
    "removed_db",
    "dominant_freq_hz",
    "error",
)


def _finite(value: Any) -> Any:
    """Replace NaN/inf so the JSON output stays standards-compliant."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_finite(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def _escape(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def markdown_table(
    frame: pd.DataFrame,
    *,
    columns: Optional[Sequence[str]] = None,
    float_format: str = "{:.4g}",
    max_rows: Optional[int] = None,
) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    if frame.empty:
        return "_no rows_"
    view = frame[list(columns)] if columns else frame
    if max_rows is not None and len(view) > max_rows:
        view = view.head(max_rows)

    headers = [str(column) for column in view.columns]
    rendered: List[List[str]] = []
    for _, row in view.iterrows():
        cells = []
        for value in row.tolist():
            if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
                cells.append(float_format.format(float(value)))
            elif value is None or (isinstance(value, float) and math.isnan(value)):
                cells.append("")
            else:
                cells.append(_escape(value))
        rendered.append(cells)

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join([" --- "] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(cells) + " |" for cells in rendered)
    if max_rows is not None and len(frame) > max_rows:
        lines.append(f"\n_showing {max_rows} of {len(frame)} rows_")
    return "\n".join(lines)


def _config_section(config: PipelineConfig) -> str:
    cleaning = config.cleaning
    lines = [
        "### Filter chain",
        "",
        "| # | filter | parameters |",
        "| --- | --- | --- |",
    ]
    for index, spec in enumerate(config.filters, start=1):
        params = ", ".join(f"{key}={value}" for key, value in spec.params.items()) or "-"
        lines.append(f"| {index} | `{spec.name}` | {_escape(params)} |")
    lines += [
        "",
        "### Cleaning rules",
        "",
        f"- missing values: `{cleaning.missing_strategy}` "
        f"(long-gap threshold {cleaning.max_gap_samples} samples)",
        f"- impulse repair: `{cleaning.outlier_method}` "
        f"(window {cleaning.outlier_window}, threshold {cleaning.outlier_threshold} sigma)",
        f"- duplicate timestamps dropped: `{cleaning.drop_duplicate_timestamps}`",
        f"- target sample rate: "
        f"{'native' if cleaning.target_sample_rate is None else f'{cleaning.target_sample_rate:g} Hz'}",
        f"- detrend: `{cleaning.detrend}`",
    ]
    return "\n".join(lines)


def build_markdown_report(
    batch: BatchResult,
    config: PipelineConfig,
    *,
    generated_at: Optional[datetime] = None,
    extra_sections: Optional[Sequence[str]] = None,
) -> str:
    """Assemble the human-readable ``report.md`` body."""
    stamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    summary = batch.summary()
    lines: List[str] = [
        "# Signal ETL batch report",
        "",
        f"Generated at {stamp} by signal-etl {__version__}.",
        "",
        "## Run summary",
        "",
        f"- files processed: **{summary['files_total']}** "
        f"(ok {summary['files_ok']}, failed {summary['files_failed']})",
        f"- rows in / out: {summary['rows_in']} / {summary['rows_out']}",
        f"- missing values filled: {summary['missing_values_filled']}",
        f"- impulse outliers repaired: {summary['outliers_repaired']}",
        f"- files resampled onto a uniform grid: {summary['files_resampled']}",
        f"- mean estimated SNR: {summary['mean_snr_raw_db']:.2f} dB (raw) -> "
        f"{summary['mean_snr_denoised_db']:.2f} dB (denoised), "
        f"gain {summary['mean_snr_gain_db']:+.2f} dB",
        f"- mean energy discarded by the filter chain: {summary['mean_removed_db']:.2f} dB",
        f"- elapsed: {summary['elapsed_s']} s ({summary['files_per_second']} files/s)",
        "",
        "## Files",
        "",
        markdown_table(batch.manifest, columns=MANIFEST_COLUMNS, max_rows=50),
    ]

    failures = [item for item in batch.results if not item.ok]
    if failures:
        lines += ["", "## Failures", "", "| file | reason |", "| --- | --- |"]
        lines += [f"| {_escape(item.path.name)} | {_escape(item.error)} |" for item in failures]

    warned = [(item.path.name, warning) for item in batch.results for warning in item.warnings]
    if warned:
        lines += ["", "## Data quality warnings", "", "| file | warning |", "| --- | --- |"]
        lines += [f"| {_escape(name)} | {_escape(text)} |" for name, text in warned]

    if not batch.stages.empty:
        aggregated = (
            batch.stages.groupby(["stage", "filter"], as_index=False)
            .agg(mean_removed_db=("removed_db", "mean"), mean_residual_rms=("residual_rms", "mean"))
            .sort_values("stage")
        )
        lines += [
            "",
            "## Contribution per filter stage",
            "",
            markdown_table(aggregated, float_format="{:.4g}"),
        ]

    lines += ["", "## Configuration", "", _config_section(config)]
    if extra_sections:
        lines += ["", *extra_sections]
    for warning in batch.warnings:
        lines += ["", f"> **Warning:** {_escape(warning)}"]
    return "\n".join(lines) + "\n"


def build_json_report(
    batch: BatchResult, config: PipelineConfig, *, generated_at: Optional[datetime] = None
) -> Dict[str, Any]:
    stamp = (generated_at or datetime.now()).isoformat(timespec="seconds")
    return _finite(
        {
            "generated_at": stamp,
            "summary": batch.summary(),
            "config": config.to_dict(),
            "files": [item.manifest_row() for item in batch.results],
            "warnings": list(batch.warnings),
        }
    )


def write_series(result: FileResult, directory: Path) -> Optional[Path]:
    """Write the per-file raw/denoised series next to the aggregate tables."""
    if result.frame is None or result.frame.empty:
        return None
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{result.path.stem}.csv"
    result.frame.to_csv(target, index=False, float_format="%.6g")
    return target


def _write_excel(batch: BatchResult, path: Path) -> bool:
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            batch.manifest.to_excel(writer, sheet_name="manifest", index=False)
            if not batch.features.empty:
                batch.features.to_excel(writer, sheet_name="features", index=False)
            if not batch.stages.empty:
                batch.stages.to_excel(writer, sheet_name="filter_stages", index=False)
            pd.DataFrame([batch.summary()]).T.rename(columns={0: "value"}).to_excel(
                writer, sheet_name="summary"
            )
    except (ImportError, ValueError):
        return False
    return True


def write_outputs(
    batch: BatchResult,
    output_dir: Path | str,
    config: PipelineConfig,
    *,
    plot: bool = False,
    extra_tables: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Path]:
    """Write every requested artefact and return ``{artefact: path}``."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    formats = set(config.report.formats)

    # The tidy tables are always written; they are the primary machine-readable output.
    manifest_path = root / "manifest.csv"
    batch.manifest.to_csv(manifest_path, index=False, float_format="%.6g")
    written["manifest"] = manifest_path
    features_path = root / "features.csv"
    batch.features.to_csv(features_path, index=False, float_format="%.6g")
    written["features"] = features_path
    if not batch.stages.empty:
        stages_path = root / "filter_stages.csv"
        batch.stages.to_csv(stages_path, index=False, float_format="%.6g")
        written["filter_stages"] = stages_path

    for name, table in (extra_tables or {}).items():
        if table is None or table.empty:
            continue
        target = root / f"{name}.csv"
        table.to_csv(target, index=False, float_format="%.6g")
        written[name] = target

    if "markdown" in formats:
        report_path = root / "report.md"
        report_path.write_text(build_markdown_report(batch, config), encoding="utf-8")
        written["report_md"] = report_path

    if "json" in formats:
        json_path = root / "report.json"
        json_path.write_text(
            json.dumps(build_json_report(batch, config), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written["report_json"] = json_path

    if "excel" in formats:
        if _write_excel(batch, root / "summary.xlsx"):
            written["summary_xlsx"] = root / "summary.xlsx"

    if config.report.save_series:
        series_dir = root / SERIES_DIRNAME
        for result in batch.results:
            target = write_series(result, series_dir)
            if target is not None:
                written.setdefault("series_dir", series_dir)

    if plot or config.report.plots:
        from .plotting import plot_batch_summary, plot_file, plots_available

        if plots_available():
            plot_dir = root / PLOT_DIRNAME
            plot_dir.mkdir(parents=True, exist_ok=True)
            budget = int(config.report.max_plots)
            drawn = 0
            for result in batch.results:
                if drawn >= budget or not result.ok:
                    continue
                target = plot_file(result, plot_dir / f"{result.path.stem}.png")
                if target is not None:
                    drawn += 1
            summary_plot = plot_batch_summary(batch, plot_dir / "batch_summary.png")
            if summary_plot is not None:
                written["batch_summary_plot"] = summary_plot
            written.setdefault("plot_dir", plot_dir)

    return written
