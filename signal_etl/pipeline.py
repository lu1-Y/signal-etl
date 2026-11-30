"""Batch orchestration.

The contract for a batch run is simple: one bad file must never take the job
down.  Every input is processed independently, failures are captured with their
reason and kept in the manifest next to the successes, and the whole run can be
parallelised because :class:`FileResult` is picklable and side-effect free.
"""

from __future__ import annotations

import itertools
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .cleaning import CleanStats, clean
from .config import PipelineConfig
from .errors import LoadError, SignalETLError
from .features import extract_features, tonal_peaks
from .filters import StageResult, apply_chain
from .loader import LoadedFrame, discover_files, load_waveform
from .metrics import estimate_snr_db, kept_to_removed_db, removed_energy_db

ProgressHook = Callable[[int, int, "FileResult"], None]

# Stages that discard everything outside a band, and the parameter that names
# the upper edge of what survives.  Used to warn when a real tone falls outside.
_BAND_LIMIT_PARAMS: Dict[str, str] = {
    "butter_lowpass": "cutoff",
    "butter_bandpass": "high",
}


@dataclass(frozen=True)
class ChannelResult:
    """Denoising outcome and descriptors for a single channel."""

    name: str
    raw: np.ndarray
    denoised: np.ndarray
    features_raw: Dict[str, float]
    features_denoised: Dict[str, float]
    stages: Tuple[StageResult, ...]
    snr_raw_db: float
    snr_denoised_db: float
    snr_gain_db: float
    residual_ratio_db: float
    removed_db: float


@dataclass(frozen=True)
class FileResult:
    """Everything the report layer needs about one input file."""

    path: Path
    status: str  # "ok" | "failed"
    error: Optional[str]
    sample_rate: float
    time_source: str
    stats: CleanStats
    channels: Tuple[ChannelResult, ...] = ()
    frame: Optional[pd.DataFrame] = None
    extra_warnings: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def warnings(self) -> Tuple[str, ...]:
        return tuple(self.stats.warnings) + tuple(self.extra_warnings)

    @property
    def primary(self) -> Optional[ChannelResult]:
        return self.channels[0] if self.channels else None

    def manifest_row(self) -> Dict[str, Any]:
        mean = _mean_across_channels
        primary = self.primary
        return {
            "file": self.path.name,
            "path": str(self.path),
            "status": self.status,
            "error": self.error or "",
            "channels": len(self.channels),
            "channel_names": ",".join(ch.name for ch in self.channels),
            "time_source": self.time_source,
            "rows_in": self.stats.rows_in,
            "rows_out": self.stats.rows_out,
            "duration_s": round(self.stats.rows_out / self.sample_rate, 6) if self.sample_rate else 0.0,
            "sample_rate_in_hz": round(self.stats.sample_rate_in, 4),
            "sample_rate_hz": round(self.stats.sample_rate_out or self.sample_rate, 4),
            "duplicate_timestamps": self.stats.duplicate_timestamps,
            "missing_values": self.stats.missing_values,
            "filled_values": self.stats.filled_values,
            "outliers_repaired": self.stats.outliers_repaired,
            "longest_gap": self.stats.longest_gap,
            "long_gaps": self.stats.long_gaps,
            "resampled": self.stats.resampled,
            "snr_raw_db": mean(self.channels, "snr_raw_db"),
            "snr_denoised_db": mean(self.channels, "snr_denoised_db"),
            "snr_gain_db": mean(self.channels, "snr_gain_db"),
            "residual_ratio_db": mean(self.channels, "residual_ratio_db"),
            "removed_db": mean(self.channels, "removed_db"),
            "rms_raw": mean(self.channels, "rms_raw"),
            "rms_denoised": mean(self.channels, "rms_denoised"),
            "dominant_freq_hz": primary.features_denoised.get("dominant_freq_hz", 0.0) if primary else 0.0,
            "warnings": "; ".join(self.stats.warnings),
        }

    def feature_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for channel in self.channels:
            base = {
                "file": self.path.name,
                "channel": channel.name,
                "sample_rate_hz": round(self.sample_rate, 4),
                "snr_raw_db": channel.snr_raw_db,
                "snr_denoised_db": channel.snr_denoised_db,
                "snr_gain_db": channel.snr_gain_db,
                "residual_ratio_db": channel.residual_ratio_db,
                "removed_db": channel.removed_db,
            }
            for key, value in channel.features_raw.items():
                base[f"raw__{key}"] = value
            for key, value in channel.features_denoised.items():
                base[f"denoised__{key}"] = value
            rows.append(base)
        return rows

    def stage_rows(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for channel in self.channels:
            for position, stage in enumerate(channel.stages, start=1):
                rows.append(
                    {
                        "file": self.path.name,
                        "channel": channel.name,
                        "stage": position,
                        "filter": stage.name,
                        "rms_in": stage.rms_in,
                        "rms_out": stage.rms_out,
                        "residual_rms": stage.residual_rms,
                        "removed_db": stage.removed_db,
                    }
                )
        return rows


def _mean_across_channels(channels: Sequence[ChannelResult], key: str) -> float:
    if not channels:
        return 0.0
    if key == "rms_raw":
        values = [ch.features_raw.get("rms", 0.0) for ch in channels]
    elif key == "rms_denoised":
        values = [ch.features_denoised.get("rms", 0.0) for ch in channels]
    else:
        values = [getattr(ch, key) for ch in channels]
    return float(np.mean(values)) if values else 0.0


def _passband_limit(specs: Sequence[Any]) -> Optional[Tuple[str, float]]:
    """Tightest upper frequency edge the chain imposes, with its stage name."""
    limit: Optional[Tuple[str, float]] = None
    for spec in specs:
        key = _BAND_LIMIT_PARAMS.get(getattr(spec, "name", ""))
        if key is None:
            continue
        try:
            edge = float(spec.params[key])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(edge) and (limit is None or edge < limit[1]):
            limit = (str(spec.name), edge)
    return limit


def _passband_warnings(
    channels: Sequence[ChannelResult], specs: Sequence[Any], fs: float, config: PipelineConfig
) -> List[str]:
    """Warn when a tonal peak of the raw signal sits above a configured cutoff.

    A low-pass cannot tell interference from signal, so this is the one place
    where silently deleting useful content can be caught before it happens.
    """
    limit = _passband_limit(specs)
    if limit is None or fs <= 0.0:
        return []
    stage, edge = limit
    if edge >= fs / 2.0:
        return []

    warnings: List[str] = []
    for channel in channels:
        above = sorted(
            frequency
            for frequency, _strength in tonal_peaks(channel.raw, fs, config.features)
            if frequency > edge
        )
        if not above:
            continue
        listing = ", ".join(f"{frequency:g}" for frequency in above[:4])
        warnings.append(
            f"channel {channel.name!r}: tonal content at {listing} Hz lies above the "
            f"{edge:g} Hz passband of '{stage}' and is therefore attenuated; raise the "
            "cutoff if that content is signal rather than interference"
        )
    return warnings


@dataclass(frozen=True)
class BatchResult:
    results: Tuple[FileResult, ...]
    manifest: pd.DataFrame
    features: pd.DataFrame
    stages: pd.DataFrame
    elapsed_s: float
    warnings: Tuple[str, ...] = ()

    @property
    def ok_count(self) -> int:
        return sum(1 for item in self.results if item.ok)

    @property
    def failed_count(self) -> int:
        return len(self.results) - self.ok_count

    @property
    def failures(self) -> Tuple[FileResult, ...]:
        return tuple(item for item in self.results if not item.ok)

    def summary(self) -> Dict[str, Any]:
        ok_results = [item for item in self.results if item.ok]
        throughput = len(self.results) / self.elapsed_s if self.elapsed_s > 0 else 0.0
        return {
            "files_total": len(self.results),
            "files_ok": len(ok_results),
            "files_failed": self.failed_count,
            "rows_in": int(sum(item.stats.rows_in for item in ok_results)),
            "rows_out": int(sum(item.stats.rows_out for item in ok_results)),
            "missing_values_filled": int(sum(item.stats.filled_values for item in ok_results)),
            "outliers_repaired": int(sum(item.stats.outliers_repaired for item in ok_results)),
            "files_resampled": int(sum(1 for item in ok_results if item.stats.resampled)),
            "mean_snr_raw_db": _column_mean(self.manifest, "snr_raw_db", ok_results),
            "mean_snr_denoised_db": _column_mean(self.manifest, "snr_denoised_db", ok_results),
            "mean_snr_gain_db": _column_mean(self.manifest, "snr_gain_db", ok_results),
            "mean_removed_db": _column_mean(self.manifest, "removed_db", ok_results),
            "elapsed_s": round(self.elapsed_s, 3),
            "files_per_second": round(throughput, 2),
        }


def _column_mean(
    manifest: pd.DataFrame, column: str, ok_results: Sequence[FileResult]
) -> float:
    if manifest.empty or not ok_results:
        return 0.0
    names = {item.path.name for item in ok_results}
    subset = manifest[manifest["file"].isin(names)][column]
    return float(np.mean(subset.to_numpy(dtype=np.float64))) if len(subset) else 0.0


def _build_frame(cleaned: Any, channels: Sequence[ChannelResult]) -> pd.DataFrame:
    frame = pd.DataFrame({"time": cleaned.data["time"].to_numpy(dtype=np.float64)})
    for channel in channels:
        frame[f"{channel.name}_raw"] = channel.raw
        frame[f"{channel.name}_denoised"] = channel.denoised
    return frame


def _failure(path: Path, error: str) -> FileResult:
    return FileResult(
        path=Path(path),
        status="failed",
        error=error,
        sample_rate=0.0,
        time_source="unknown",
        stats=CleanStats(),
    )


def process_file(path: Path | str, config: PipelineConfig | None = None) -> FileResult:
    """Load, clean, denoise and describe a single file."""
    config = config or PipelineConfig()
    file_path = Path(path)
    try:
        loaded: LoadedFrame = load_waveform(file_path, config)
        cleaned = clean(loaded, config.cleaning)
        fs = cleaned.sample_rate

        channels: List[ChannelResult] = []
        for name in cleaned.value_columns:
            raw = cleaned.channel(name)
            trace = apply_chain(raw, fs, config.filters, trace=True)
            denoised = trace.output
            snr_raw = estimate_snr_db(raw)
            snr_denoised = estimate_snr_db(denoised)
            channels.append(
                ChannelResult(
                    name=name,
                    raw=raw,
                    denoised=denoised,
                    features_raw=extract_features(raw, fs, config.features),
                    features_denoised=extract_features(denoised, fs, config.features),
                    stages=trace.stages,
                    snr_raw_db=snr_raw,
                    snr_denoised_db=snr_denoised,
                    snr_gain_db=snr_denoised - snr_raw,
                    residual_ratio_db=kept_to_removed_db(raw, denoised),
                    removed_db=removed_energy_db(raw, denoised),
                )
            )

        return FileResult(
            path=file_path,
            status="ok",
            error=None,
            sample_rate=fs,
            time_source=loaded.time_source,
            stats=cleaned.stats,
            channels=tuple(channels),
            frame=_build_frame(cleaned, channels),
            extra_warnings=tuple(
                _passband_warnings(channels, config.filters, fs, config)
            ),
        )
    except SignalETLError as exc:
        return _failure(file_path, f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - a batch must survive unexpected errors
        return _failure(file_path, f"{type(exc).__name__}: {exc}")


def _worker(payload: Tuple[Path, PipelineConfig]) -> FileResult:
    path, config = payload
    return process_file(path, config)


def _resolve_jobs(jobs: int, total: int) -> int:
    if jobs <= 1 or total <= 1:
        return 1
    return int(min(jobs, total))


def run_batch(
    paths: Sequence[Path | str],
    config: PipelineConfig | None = None,
    *,
    jobs: Optional[int] = None,
    progress: Optional[ProgressHook] = None,
) -> BatchResult:
    """Process every path, optionally in parallel, and assemble the tables."""
    config = config or PipelineConfig()
    targets = [Path(item) for item in paths]
    requested_jobs = _resolve_jobs(int(jobs if jobs is not None else config.jobs), len(targets))
    warnings: List[str] = []
    started = time.perf_counter()
    results: List[FileResult] = []

    if requested_jobs > 1:
        try:
            payloads = list(zip(targets, itertools.repeat(config)))
            with ProcessPoolExecutor(max_workers=requested_jobs) as pool:
                for index, result in enumerate(pool.map(_worker, payloads), start=1):
                    results.append(result)
                    if progress:
                        progress(index, len(targets), result)
        except Exception as exc:  # noqa: BLE001 - multiprocessing is best-effort
            warnings.append(
                f"parallel execution with {requested_jobs} workers failed ({type(exc).__name__}: {exc}); "
                "falling back to serial processing"
            )
            results = []
            requested_jobs = 1

    if requested_jobs == 1:
        for index, target in enumerate(targets, start=1):
            result = process_file(target, config)
            results.append(result)
            if progress:
                progress(index, len(targets), result)

    elapsed = time.perf_counter() - started
    manifest = pd.DataFrame([item.manifest_row() for item in results])
    features = pd.DataFrame([row for item in results for row in item.feature_rows()])
    stages = pd.DataFrame([row for item in results for row in item.stage_rows()])
    return BatchResult(
        results=tuple(results),
        manifest=manifest,
        features=features,
        stages=stages,
        elapsed_s=elapsed,
        warnings=tuple(warnings),
    )


def run_directory(
    root: Path | str,
    config: PipelineConfig | None = None,
    *,
    jobs: Optional[int] = None,
    progress: Optional[ProgressHook] = None,
) -> BatchResult:
    """Discover inputs under ``root`` and run the batch over them."""
    paths = discover_files(root)
    if not paths:
        raise LoadError(f"no CSV/TSV/TXT/DAT inputs found under {root}")
    return run_batch(paths, config, jobs=jobs, progress=progress)
