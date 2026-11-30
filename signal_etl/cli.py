"""Command line interface.

Sub-commands:

``run``       batch-process a directory of waveform exports
``demo``      generate the synthetic dataset, run the batch, score it, plot it
``evaluate``  re-score an existing output directory against dataset truth
``show-config``  print the resolved configuration as JSON
``filters``   list the available filter stages and their parameters
"""

from __future__ import annotations

import argparse
import inspect
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from ._version import __version__
from .config import FilterSpec, PipelineConfig, load_config
from .errors import SignalETLError
from .evaluate import EvaluationResult, evaluate_dataset
from .filters import FILTERS, available_filters
from .pipeline import BatchResult, FileResult, run_batch, run_directory
from .report import markdown_table, write_outputs
from .sample_data import DEFAULT_SEED, Dataset, generate_dataset

DEFAULT_DEMO_WORKDIR = "signal-etl-demo"
EXIT_OK = 0
EXIT_STRICT_FAILURE = 1
EXIT_USAGE = 2


# --------------------------------------------------------------------------
# configuration assembly
# --------------------------------------------------------------------------
def _override_filters(
    filters: Sequence[FilterSpec], lowpass: Optional[float], notch: Optional[float]
) -> tuple:
    """Patch the low-pass cutoff / mains notch from the command line."""
    updated: List[FilterSpec] = []
    for spec in filters:
        if spec.name == "butter_lowpass" and lowpass is not None:
            updated.append(replace(spec, params={**spec.params, "cutoff": lowpass}))
        elif spec.name == "notch" and notch is not None:
            if notch <= 0:
                continue  # --notch-hz 0 disables the mains stage
            updated.append(replace(spec, params={**spec.params, "freq": notch}))
        else:
            updated.append(spec)
    return tuple(updated)


def build_config(args: argparse.Namespace) -> PipelineConfig:
    """Layer CLI overrides on top of the config file (or the built-in default)."""
    config = load_config(getattr(args, "config", None))
    overrides: Dict[str, object] = {}
    if getattr(args, "time_column", None):
        overrides["time_column"] = args.time_column
    if getattr(args, "value_columns", None):
        overrides["value_columns"] = tuple(args.value_columns)
    if getattr(args, "sample_rate", None):
        overrides["fallback_sample_rate"] = float(args.sample_rate)
    if getattr(args, "jobs", None):
        overrides["jobs"] = int(args.jobs)
    if overrides:
        config = replace(config, **overrides)

    lowpass = getattr(args, "lowpass_hz", None)
    notch = getattr(args, "notch_hz", None)
    if lowpass is not None or notch is not None:
        config = replace(config, filters=_override_filters(config.filters, lowpass, notch))

    formats = getattr(args, "formats", None)
    report_overrides: Dict[str, object] = {}
    if formats:
        report_overrides["formats"] = tuple(item.strip() for item in formats.split(",") if item.strip())
    if getattr(args, "no_series", False):
        report_overrides["save_series"] = False
    if getattr(args, "plots", False):
        report_overrides["plots"] = True
    if getattr(args, "excel", False):
        current = report_overrides.get("formats", config.report.formats)
        report_overrides["formats"] = tuple(dict.fromkeys((*current, "excel")))
    if report_overrides:
        config = replace(config, report=replace(config.report, **report_overrides))
    return config


# --------------------------------------------------------------------------
# console output
# --------------------------------------------------------------------------
def make_progress(stream, quiet: bool = False) -> Callable[[int, int, FileResult], None]:
    def progress(index: int, total: int, result: FileResult) -> None:
        if quiet:
            return
        flag = "ok  " if result.ok else "FAIL"
        if result.ok:
            primary = result.primary
            snr_text = (
                f"SNR {primary.snr_raw_db:5.1f} -> {primary.snr_denoised_db:5.1f} dB "
                f"({primary.snr_gain_db:+.1f})"
                if primary
                else ""
            )
            detail = (
                f"{result.stats.rows_in} -> {result.stats.rows_out} rows  "
                f"fs={result.sample_rate:g} Hz  {snr_text}"
            )
        else:
            detail = (result.error or "")[:96]
        stream.write(f"[{index:>3}/{total}] {result.path.name:<28} {flag} {detail}\n")
        stream.flush()

    return progress


def print_batch_summary(
    batch: BatchResult, written: Dict[str, Path], stream=None
) -> None:
    # Resolved at call time so redirect_stdout and embedded callers both work.
    stream = stream if stream is not None else sys.stdout
    summary = batch.summary()
    stream.write("\n--- summary " + "-" * 60 + "\n")
    stream.write(
        f"files: {summary['files_total']} total, {summary['files_ok']} ok, "
        f"{summary['files_failed']} failed\n"
    )
    stream.write(
        f"rows: {summary['rows_in']} in -> {summary['rows_out']} out | "
        f"filled {summary['missing_values_filled']} missing, "
        f"repaired {summary['outliers_repaired']} outliers, "
        f"resampled {summary['files_resampled']} file(s)\n"
    )
    stream.write(
        f"SNR estimate: {summary['mean_snr_raw_db']:.2f} dB -> "
        f"{summary['mean_snr_denoised_db']:.2f} dB, gain {summary['mean_snr_gain_db']:+.2f} dB "
        f"(mean energy removed "
        f"{summary['mean_removed_db']:.2f} dB)\n"
    )
    stream.write(
        f"elapsed: {summary['elapsed_s']} s ({summary['files_per_second']} files/s)\n"
    )
    for warning in batch.warnings:
        stream.write(f"warning: {warning}\n")
    if written:
        stream.write("outputs:\n")
        for key in sorted(written):
            stream.write(f"  - {key}: {written[key]}\n")


def print_evaluation(evaluation: EvaluationResult, stream=None) -> None:
    stream = stream if stream is not None else sys.stdout
    summary = evaluation.summary
    stream.write("\n--- evaluation against ground truth " + "-" * 32 + "\n")
    if evaluation.table.empty:
        stream.write("no channels could be scored\n")
    else:
        stream.write(
            f"channels scored: {int(summary['channels_evaluated'])}\n"
            f"mean RMSE: {summary['mean_rmse_before']:.4g} (raw) -> "
            f"{summary['mean_rmse_after']:.4g} (denoised), "
            f"reduction {summary['mean_rmse_reduction_pct']:.1f}% "
            f"(worst {summary['min_rmse_reduction_pct']:.1f}%)\n"
            f"mean correlation with truth after denoising: {summary['mean_corr_after']:.4f}\n"
            f"SNR estimator error vs truth: {summary['snr_in_bias_db']:+.2f} dB mean bias "
            f"({summary['mean_abs_snr_in_err_db']:.2f} dB mean |error|) on the input, "
            f"{summary['snr_out_bias_db']:+.2f} dB ({summary['mean_abs_snr_out_err_db']:.2f} dB) "
            f"on the output\n"
            f"note: the output figure is optimistic because the estimator assumes white "
            f"noise while a low-passed residual is band-limited; treat snr_denoised_db as "
            f"an upper bound and rmse_reduction_pct as the measured result\n"
        )
        stream.write("\n" + markdown_table(
            evaluation.table,
            columns=(
                "file",
                "channel",
                "snr_in_true_db",
                "snr_in_est_db",
                "rmse_before",
                "rmse_after",
                "rmse_reduction_pct",
                "corr_after",
                "snr_out_true_db",
                "snr_out_est_db",
            ),
            max_rows=20,
        ) + "\n")
    for item in evaluation.status_mismatches:
        stream.write(f"status mismatch: {item}\n")
    for item in evaluation.missing:
        stream.write(f"not scored: {item}\n")


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> int:
    config = build_config(args)
    progress = make_progress(sys.stdout, args.quiet)
    try:
        batch = run_directory(args.input, config, jobs=args.jobs, progress=progress)
    except SignalETLError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_USAGE
    written = write_outputs(batch, args.output, config, plot=args.plots)
    if not args.quiet:
        print_batch_summary(batch, written)
    if args.strict and batch.failed_count:
        return EXIT_STRICT_FAILURE
    return EXIT_OK


def cmd_demo(args: argparse.Namespace) -> int:
    workdir = Path(args.workdir)
    dataset_root = workdir / "dataset"
    output_dir = workdir / "output"
    if not args.quiet:
        sys.stdout.write(
            f"generating synthetic dataset ({args.duration:g}s per record, seed {args.seed}) "
            f"-> {dataset_root}\n"
        )
    dataset = generate_dataset(dataset_root, duration_s=args.duration, seed=args.seed)

    config = build_config(args)
    paths = [dataset.root / entry.raw_path for entry in dataset.entries]
    progress = make_progress(sys.stdout, args.quiet)
    batch = run_batch(paths, config, jobs=args.jobs, progress=progress)
    written = write_outputs(batch, output_dir, config, plot=args.plots)

    actual_status = {result.path.stem: result.status for result in batch.results}
    evaluation = evaluate_dataset(dataset, output_dir, actual_status=actual_status)
    if not evaluation.table.empty:
        evaluation_path = output_dir / "evaluation.csv"
        evaluation.table.to_csv(evaluation_path, index=False, float_format="%.6g")
        written["evaluation"] = evaluation_path

    if not args.quiet:
        print_batch_summary(batch, written)
        print_evaluation(evaluation)
        sys.stdout.write("\nself-check\n")
        expected_failures = sum(1 for e in dataset.entries if e.expected_status != "ok")
        sys.stdout.write(
            f"  {len(dataset.entries)} records, {expected_failures} designed to fail; "
            f"batch reported {batch.failed_count} failure(s), "
            f"{len(evaluation.status_mismatches)} status mismatch(es)\n"
        )
        report_md = output_dir / "report.md"
        sys.stdout.write(f"  full report: {report_md}\n")

    return EXIT_OK if evaluation.ok else EXIT_STRICT_FAILURE


def cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        dataset = Dataset.load(args.dataset)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_USAGE
    evaluation = evaluate_dataset(dataset, args.processed)
    if not args.quiet:
        print_evaluation(evaluation)
    if not evaluation.table.empty:
        target = Path(args.processed) / "evaluation.csv"
        evaluation.table.to_csv(target, index=False, float_format="%.6g")
        if not args.quiet:
            sys.stdout.write(f"\nwrote {target}\n")
    return EXIT_OK if evaluation.ok else EXIT_STRICT_FAILURE


def cmd_show_config(args: argparse.Namespace) -> int:
    config = build_config(args)
    sys.stdout.write(config.to_json() + "\n")
    return EXIT_OK


def cmd_filters(_args: argparse.Namespace) -> int:
    sys.stdout.write(f"signal-etl {__version__}: {len(FILTERS)} filter stages available\n\n")
    for name in available_filters():
        func = FILTERS[name]
        signature = inspect.signature(func)
        params = ", ".join(
            parameter.name
            for parameter in signature.parameters.values()
            if parameter.name not in {"x", "fs"}
        )
        summary = inspect.getdoc(func).splitlines()[0] if inspect.getdoc(func) else ""
        sys.stdout.write(f"  {name:<18} ({params})\n      {summary}\n")
    return EXIT_OK


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=None, help="JSON/TOML/YAML config file")
    parser.add_argument("--jobs", type=int, default=None, help="parallel workers (default: serial)")
    parser.add_argument("--time-column", dest="time_column", default=None, help="force the time column name")
    parser.add_argument(
        "--value-columns",
        dest="value_columns",
        nargs="+",
        default=None,
        help="restrict processing to these channel columns",
    )
    parser.add_argument(
        "--sample-rate",
        dest="sample_rate",
        type=float,
        default=None,
        help="sampling rate to assume when a file has no usable time column",
    )
    parser.add_argument(
        "--lowpass-hz",
        dest="lowpass_hz",
        type=float,
        default=None,
        help="override the low-pass cutoff",
    )
    parser.add_argument(
        "--notch-hz",
        dest="notch_hz",
        type=float,
        default=None,
        help="override the mains notch frequency (0 disables the stage)",
    )
    parser.add_argument(
        "--formats",
        default=None,
        help="comma-separated report formats: csv,markdown,json,excel",
    )
    parser.add_argument(
        "--excel", action="store_true", help="also write summary.xlsx (needs openpyxl)"
    )
    parser.add_argument(
        "--no-series",
        dest="no_series",
        action="store_true",
        help="skip per-file series output",
    )
    parser.add_argument("--plots", action="store_true", help="render PNG diagnostics (needs matplotlib)")
    parser.add_argument("--quiet", action="store_true", help="only print errors")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signal-etl",
        description="Batch cleaning, denoising and feature extraction for sampled waveform exports.",
    )
    parser.add_argument("--version", action="version", version=f"signal-etl {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="batch-process a directory of waveform files")
    _add_config_arguments(run_parser)
    run_parser.add_argument("--input", "-i", type=Path, required=True, help="input file or directory")
    run_parser.add_argument("--output", "-o", type=Path, required=True, help="output directory")
    run_parser.add_argument("--strict", action="store_true", help="exit non-zero if any file failed")
    run_parser.set_defaults(handler=cmd_run)

    demo_parser = subparsers.add_parser(
        "demo", help="generate a synthetic dataset, run the pipeline and score it"
    )
    _add_config_arguments(demo_parser)
    demo_parser.add_argument("--workdir", default=DEFAULT_DEMO_WORKDIR, help="where to put data and outputs")
    demo_parser.add_argument("--duration", type=float, default=2.0, help="seconds per synthetic record")
    demo_parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for reproducibility")
    demo_parser.set_defaults(handler=cmd_demo, plots=True)

    evaluate_parser = subparsers.add_parser("evaluate", help="score existing outputs against dataset truth")
    evaluate_parser.add_argument(
        "--dataset", type=Path, required=True, help="directory holding _dataset.json"
    )
    evaluate_parser.add_argument("--processed", type=Path, required=True, help="output directory from a run")
    evaluate_parser.add_argument("--quiet", action="store_true")
    evaluate_parser.set_defaults(handler=cmd_evaluate)

    config_parser = subparsers.add_parser("show-config", help="print the resolved configuration as JSON")
    _add_config_arguments(config_parser)
    config_parser.set_defaults(handler=cmd_show_config)

    filters_parser = subparsers.add_parser("filters", help="list available filter stages")
    filters_parser.set_defaults(handler=cmd_filters)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:  # pragma: no cover - argparse enforces a sub-command
        parser.print_help()
        return EXIT_USAGE
    try:
        return int(handler(args))
    except KeyboardInterrupt:  # pragma: no cover
        sys.stderr.write("interrupted\n")
        return 130
    except SignalETLError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
