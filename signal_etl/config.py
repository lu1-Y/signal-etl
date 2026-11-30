"""Typed, declarative pipeline configuration.

A batch job is fully described by a :class:`PipelineConfig`.  It can be built
in code (the dataclasses are frozen and hashable where practical) or loaded
from a JSON / TOML / YAML file, which keeps job definitions reviewable and
diffable in version control instead of buried in command line flags.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .errors import ConfigError

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]

try:  # optional dependency
    import yaml
except ModuleNotFoundError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

MISSING_STRATEGIES = ("interpolate", "ffill", "zero", "drop")
OUTLIER_METHODS = ("mad", "none")
DETREND_MODES = ("none", "constant", "linear")
REPORT_FORMATS = ("csv", "markdown", "json", "excel")
CONFIG_SUFFIXES = (".json", ".toml", ".yaml", ".yml")

PathLike = Union[str, Path]


def _one_of(value: str, allowed: Sequence[str], label: str) -> str:
    if value not in allowed:
        raise ConfigError(f"{label} must be one of {list(allowed)}, got {value!r}")
    return value


def _positive(value: Any, label: str, *, minimum: float = 0.0) -> float:
    number = float(value)
    if number <= minimum:
        raise ConfigError(f"{label} must be > {minimum}, got {number!r}")
    return number


@dataclass(frozen=True)
class FilterSpec:
    """One stage of the denoising chain, applied in declaration order.

    ``name`` selects a function from :data:`signal_etl.filters.FILTERS` and
    ``params`` is forwarded to it as keyword arguments.  The pipeline injects
    ``fs`` automatically, so configs never hard-code the sampling rate.
    """

    name: str
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("filter spec requires a non-empty string 'name'")
        if not isinstance(self.params, Mapping):
            raise ConfigError(f"filter params for {self.name!r} must be a mapping")

    @classmethod
    def from_any(cls, raw: Any) -> "FilterSpec":
        """Accept ``"median"``, ``{"name": ..., ...}`` or an existing spec."""
        if isinstance(raw, FilterSpec):
            return raw
        if isinstance(raw, str):
            return cls(name=raw)
        if isinstance(raw, Mapping):
            if "name" not in raw:
                raise ConfigError(f"filter spec is missing 'name': {dict(raw)!r}")
            params = {k: v for k, v in raw.items() if k != "name"}
            return cls(name=str(raw["name"]), params=params)
        raise ConfigError(f"unsupported filter spec: {raw!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, **self.params}


def default_filter_chain() -> Tuple[FilterSpec, ...]:
    """The chain used when no config is supplied.

    Order matters: impulses are removed first so they cannot smear into the
    IIR stages, narrowband mains hum is notched next, the broadband low-pass
    does the bulk of the work, and a light Savitzky-Golay pass finishes the
    residual roughness without flattening the peaks.
    """
    return (
        FilterSpec("median", {"window": 5}),
        FilterSpec("notch", {"freq": 50.0, "q": 30.0}),
        FilterSpec("butter_lowpass", {"cutoff": 150.0, "order": 4}),
        FilterSpec("savgol", {"window": 15, "polyorder": 3}),
    )


@dataclass(frozen=True)
class CleaningConfig:
    """Rules for turning a raw, possibly ragged table into an analysis frame."""

    drop_duplicate_timestamps: bool = True
    missing_strategy: str = "interpolate"
    max_gap_samples: int = 32
    outlier_method: str = "mad"
    outlier_window: int = 9
    outlier_threshold: float = 6.0
    target_sample_rate: Optional[float] = None
    uniformity_tolerance: float = 0.02
    detrend: str = "none"

    def __post_init__(self) -> None:
        _one_of(self.missing_strategy, MISSING_STRATEGIES, "missing_strategy")
        _one_of(self.outlier_method, OUTLIER_METHODS, "outlier_method")
        _one_of(self.detrend, DETREND_MODES, "detrend")
        _positive(self.max_gap_samples, "max_gap_samples")
        _positive(self.outlier_window, "outlier_window")
        _positive(self.outlier_threshold, "outlier_threshold")
        _positive(self.uniformity_tolerance, "uniformity_tolerance")
        if self.target_sample_rate is not None:
            _positive(self.target_sample_rate, "target_sample_rate")


@dataclass(frozen=True)
class FeatureConfig:
    """Controls for the spectral estimators."""

    welch_segments: int = 256
    harmonics: int = 5

    def __post_init__(self) -> None:
        _positive(self.welch_segments, "welch_segments")
        _positive(self.harmonics, "harmonics")


@dataclass(frozen=True)
class ReportConfig:
    """What the batch run should leave behind on disk."""

    formats: Tuple[str, ...] = ("csv", "markdown", "json")
    save_series: bool = True
    plots: bool = False
    max_plots: int = 12

    def __post_init__(self) -> None:
        for fmt in self.formats:
            _one_of(fmt, REPORT_FORMATS, "report format")
        _positive(self.max_plots, "max_plots")


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level job description."""

    time_column: Optional[str] = None
    value_columns: Tuple[str, ...] = ()
    fallback_sample_rate: float = 1000.0
    assume_first_column_is_time: bool = True
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    filters: Tuple[FilterSpec, ...] = field(default_factory=default_filter_chain)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    jobs: int = 1

    def __post_init__(self) -> None:
        _positive(self.fallback_sample_rate, "fallback_sample_rate")
        if int(self.jobs) < 1:
            raise ConfigError(f"jobs must be >= 1, got {self.jobs!r}")
        if not self.filters:
            raise ConfigError("at least one filter stage is required")

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "time_column": self.time_column,
            "value_columns": list(self.value_columns),
            "fallback_sample_rate": self.fallback_sample_rate,
            "assume_first_column_is_time": self.assume_first_column_is_time,
            "jobs": self.jobs,
            "cleaning": asdict(self.cleaning),
            "features": asdict(self.features),
            "report": {**asdict(self.report), "formats": list(self.report.formats)},
            "filters": [spec.to_dict() for spec in self.filters],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "PipelineConfig":
        if not isinstance(raw, Mapping):
            raise ConfigError(f"config must be a mapping, got {type(raw).__name__}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ConfigError(f"unknown config key(s): {unknown}")

        kwargs: Dict[str, Any] = {}
        for key in (
            "time_column",
            "fallback_sample_rate",
            "jobs",
            "assume_first_column_is_time",
        ):
            if key in raw:
                kwargs[key] = raw[key]
        if "value_columns" in raw:
            kwargs["value_columns"] = _as_str_tuple(raw["value_columns"], "value_columns")
        if "cleaning" in raw:
            kwargs["cleaning"] = _build_simple(CleaningConfig, raw["cleaning"])
        if "features" in raw:
            kwargs["features"] = _build_simple(FeatureConfig, raw["features"])
        if "report" in raw:
            report_raw = dict(raw["report"])
            if "formats" in report_raw:
                report_raw["formats"] = _as_str_tuple(report_raw["formats"], "formats")
            kwargs["report"] = _build_simple(ReportConfig, report_raw)
        if "filters" in raw:
            specs = raw["filters"]
            if isinstance(specs, (str, Mapping)):
                specs = [specs]
            if not isinstance(specs, Iterable):
                raise ConfigError("'filters' must be a list of filter specs")
            kwargs["filters"] = tuple(FilterSpec.from_any(item) for item in specs)
        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: PathLike) -> "PipelineConfig":
        file_path = Path(path)
        if not file_path.is_file():
            raise ConfigError(f"config file not found: {file_path}")
        suffix = file_path.suffix.lower()
        if suffix not in CONFIG_SUFFIXES:
            raise ConfigError(
                f"unsupported config format {suffix!r}; expected one of {list(CONFIG_SUFFIXES)}"
            )
        data = file_path.read_bytes()
        if suffix == ".json":
            raw = json.loads(data.decode("utf-8"))
        elif suffix == ".toml":
            if tomllib is None:
                raise ConfigError("TOML configs need Python >= 3.11; use JSON or YAML instead")
            raw = tomllib.loads(data.decode("utf-8"))
        else:
            if yaml is None:
                raise ConfigError("YAML configs need the optional 'pyyaml' dependency installed")
            raw = yaml.safe_load(data.decode("utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ConfigError(f"{file_path.name} must contain a mapping at the top level")
        return cls.from_mapping(raw)


def _as_str_tuple(value: Any, label: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, Iterable):
        raise ConfigError(f"{label} must be a string or a list of strings")
    return tuple(str(item) for item in value)


_SIMPLE_SCALARS: Dict[type, Tuple[str, ...]] = {
    CleaningConfig: tuple(f.name for f in fields(CleaningConfig)),
    FeatureConfig: tuple(f.name for f in fields(FeatureConfig)),
    ReportConfig: tuple(f.name for f in fields(ReportConfig)),
}


def _build_simple(cls: type, raw: Any) -> Any:
    """Instantiate a flat dataclass from a mapping, rejecting unknown keys."""
    if raw is None:
        return cls()
    if isinstance(raw, cls):
        return raw
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{cls.__name__} expects a mapping, got {type(raw).__name__}")
    allowed = _SIMPLE_SCALARS[cls]
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ConfigError(f"unknown {cls.__name__} key(s): {unknown}")
    return cls(**dict(raw))


def load_config(source: Optional[PathLike] = None) -> PipelineConfig:
    """Return the config from ``source``, or the built-in default."""
    if source is None:
        return PipelineConfig()
    return PipelineConfig.from_file(source)
