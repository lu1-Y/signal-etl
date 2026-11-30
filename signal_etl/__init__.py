"""signal_etl: batch cleaning, denoising and feature extraction for waveforms.

Typical use from code::

    from signal_etl import PipelineConfig, run_directory

    batch = run_directory("data/raw", PipelineConfig(), jobs=4)
    print(batch.manifest[["file", "status", "snr_raw_db", "snr_denoised_db"]])
"""

from __future__ import annotations

from ._version import __version__
from .cleaning import CleanedFrame, CleanStats, clean
from .config import (
    CleaningConfig,
    FeatureConfig,
    FilterSpec,
    PipelineConfig,
    ReportConfig,
    default_filter_chain,
    load_config,
)
from .evaluate import EvaluationResult, evaluate_dataset
from .features import extract_features, tonal_peaks
from .filters import FilterTrace, StageResult, apply_chain, available_filters
from .loader import LoadedFrame, discover_files, load_waveform
from .metrics import compare_with_truth, estimate_snr_db, kept_to_removed_db, rmse
from .pipeline import (
    BatchResult,
    ChannelResult,
    FileResult,
    process_file,
    run_batch,
    run_directory,
)
from .sample_data import Dataset, DatasetEntry, generate_dataset

__all__ = [
    "BatchResult",
    "ChannelResult",
    "CleanStats",
    "CleanedFrame",
    "CleaningConfig",
    "Dataset",
    "DatasetEntry",
    "EvaluationResult",
    "FeatureConfig",
    "FileResult",
    "FilterSpec",
    "FilterTrace",
    "LoadedFrame",
    "PipelineConfig",
    "ReportConfig",
    "StageResult",
    "__version__",
    "apply_chain",
    "available_filters",
    "clean",
    "compare_with_truth",
    "default_filter_chain",
    "discover_files",
    "estimate_snr_db",
    "evaluate_dataset",
    "extract_features",
    "generate_dataset",
    "kept_to_removed_db",
    "load_config",
    "load_waveform",
    "process_file",
    "rmse",
    "run_batch",
    "run_directory",
    "tonal_peaks",
]
