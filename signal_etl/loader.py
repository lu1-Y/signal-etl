"""Read heterogeneous waveform tables into one normalised schema.

Instrument exports are rarely consistent: the delimiter varies, the time base
may use seconds, milliseconds or epoch stamps, or be absent altogether, files
may be header-less, and encodings range from UTF-8-with-BOM to GBK.  This
module collapses that variety into a single frame shaped as ``time`` (float
seconds, starting at zero) plus one column per channel.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .errors import LoadError, SchemaError

DATA_SUFFIXES = (".csv", ".tsv", ".txt", ".dat")
DEFAULT_DELIMITERS = (",", ";", "\t", "|")
CANDIDATE_TIME_COLUMNS = (
    "time",
    "t",
    "timestamp",
    "time_s",
    "time_sec",
    "time_ms",
    "sample_time",
    "clock",
    "seconds",
    "sec",
)
ENCODING_CANDIDATES = ("utf-8-sig", "gbk", "latin-1")
HIDDEN_PREFIXES = (".", "_")
MIN_USABLE_SAMPLES = 8


@dataclass(frozen=True)
class LoadedFrame:
    """A raw table plus everything the cleaner needs to know about it."""

    path: Path
    data: pd.DataFrame
    value_columns: Tuple[str, ...]
    sample_rate: float
    time_source: str  # "column" | "synthesised"
    delimiter: str
    encoding: str
    warnings: Tuple[str, ...] = ()

    @property
    def n_samples(self) -> int:
        return int(len(self.data))

    @property
    def duration(self) -> float:
        if len(self.data) < 2:
            return 0.0
        return float(self.data["time"].iloc[-1] - self.data["time"].iloc[0])


def discover_files(
    root: Path | str,
    *,
    patterns: Optional[Sequence[str]] = None,
    suffixes: Sequence[str] = DATA_SUFFIXES,
    recursive: bool = True,
) -> List[Path]:
    """Collect candidate input files under ``root`` in a deterministic order.

    Hidden and underscore-prefixed entries are skipped so scratch files and
    generated reference data never leak into a production batch.
    """
    base = Path(root)
    if base.is_file():
        return [base]
    if not base.is_dir():
        raise LoadError(f"input path does not exist: {base}")

    globs = list(patterns) if patterns else [f"*{suffix}" for suffix in suffixes]
    found: set = set()
    for pattern in globs:
        iterator = base.rglob(pattern) if recursive else base.glob(pattern)
        for candidate in iterator:
            if not candidate.is_file():
                continue
            relative_parts = candidate.relative_to(base).parts
            if any(part.startswith(HIDDEN_PREFIXES) for part in relative_parts):
                continue
            found.add(candidate.resolve())
    return sorted(found, key=lambda item: str(item).lower())


def sniff_delimiter(text: str, candidates: Sequence[str] = DEFAULT_DELIMITERS) -> str:
    """Pick the delimiter occurring most often on the first data line."""
    first_line = ""
    for line in text.splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            first_line = line
            break
    if not first_line:
        return candidates[0]
    counts = {delimiter: first_line.count(delimiter) for delimiter in candidates}
    if max(counts.values()) == 0:
        return candidates[0]
    best = max(counts.values())
    return next(item for item in candidates if counts[item] == best)


def decode_bytes(payload: bytes) -> Tuple[str, str]:
    """Decode raw file bytes, tolerating a BOM and legacy CJK encodings."""
    for encoding in ENCODING_CANDIDATES:
        try:
            return payload.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return payload.decode("utf-8", errors="replace"), "utf-8(replace)"


def _is_number(token: str) -> bool:
    try:
        float(token)
    except (TypeError, ValueError):
        return False
    return True


def read_table(path: Path | str) -> Tuple[pd.DataFrame, str, str]:
    """Read a delimited text table, detecting header, delimiter and encoding."""
    file_path = Path(path)
    if not file_path.is_file():
        raise LoadError(f"file not found: {file_path}")
    try:
        payload = file_path.read_bytes()
    except OSError as exc:
        raise LoadError(f"cannot read {file_path}: {exc}") from exc
    if not payload.strip():
        raise LoadError(f"file is empty: {file_path}")

    text, encoding = decode_bytes(payload)
    delimiter = sniff_delimiter(text)
    body_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    body = "\n".join(body_lines)
    if not body.strip():
        raise LoadError(f"file contains only comments: {file_path}")

    tokens = [tok.strip() for tok in body.splitlines()[0].split(delimiter) if tok.strip()]
    has_header = bool(tokens) and not all(_is_number(token) for token in tokens)

    try:
        frame = pd.read_csv(
            io.StringIO(body),
            sep=delimiter,
            header=0 if has_header else None,
            engine="c",
            skip_blank_lines=True,
        )
    except (pd.errors.ParserError, ValueError, UnicodeError) as exc:
        raise LoadError(f"cannot parse {file_path.name}: {exc}") from exc

    if frame.empty or frame.shape[1] < 2:
        raise SchemaError(
            f"{file_path.name}: expected at least two columns (time plus one "
            f"channel), found {frame.shape[1]}"
        )
    if not has_header:
        frame.columns = [f"ch{index}" for index in range(frame.shape[1])]
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame, delimiter, encoding


def _looks_like_milliseconds(column: str) -> bool:
    name = str(column).strip().lower()
    return name.endswith("_ms") or name in {"ms", "timestamp_ms"}


def _pick_time_column(
    frame: pd.DataFrame, requested: Optional[str]
) -> Tuple[Optional[str], bool]:
    """Return the time column name and whether its unit is milliseconds."""
    lowered = {str(column).strip().lower(): column for column in frame.columns}
    if requested:
        match = lowered.get(requested.strip().lower())
        if match is None:
            raise SchemaError(f"configured time_column {requested!r} is not present in the file")
        return match, _looks_like_milliseconds(match)
    for candidate in CANDIDATE_TIME_COLUMNS:
        if candidate in lowered:
            return lowered[candidate], _looks_like_milliseconds(lowered[candidate])
    return None, False


def _prepare_time(values: pd.Series, in_milliseconds: bool) -> np.ndarray:
    """Convert a raw time column to float seconds relative to the first sample."""
    if pd.api.types.is_datetime64_any_dtype(values):
        # Subtract before scaling: an epoch clock loses precision once divided down.
        nanos = np.asarray(values.to_numpy()).astype("datetime64[ns]").astype(np.int64)
        seconds = nanos.astype(np.float64) / 1e9
        scale = 1.0
    else:
        seconds = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
        scale = 0.001 if in_milliseconds else 1.0
    finite = seconds[np.isfinite(seconds)]
    if finite.size == 0:
        return seconds
    return (seconds - finite[0]) * scale


def load_waveform(path: Path | str, config: Optional[PipelineConfig] = None) -> LoadedFrame:
    """Load one file into the normalised schema.

    :class:`LoadError` and :class:`SchemaError` mean the file is unusable;
    recoverable oddities come back as warnings so the batch can continue and
    the report can surface them for review.
    """
    config = config or PipelineConfig()
    file_path = Path(path)
    raw, delimiter, encoding = read_table(file_path)
    warnings: List[str] = []

    time_column, in_ms = _pick_time_column(raw, config.time_column)
    if time_column is None and config.assume_first_column_is_time:
        time_column = str(raw.columns[0])
        in_ms = _looks_like_milliseconds(time_column)
        warnings.append(
            f"no recognisable time column; assumed the first column {time_column!r} is the time base"
        )
    if config.value_columns:
        missing = [name for name in config.value_columns if name not in raw.columns]
        if missing:
            raise SchemaError(f"{file_path.name}: missing configured value column(s) {missing}")
        candidate_values: List[str] = list(config.value_columns)
    else:
        candidate_values = [name for name in raw.columns if name != time_column]

    numeric: Dict[str, np.ndarray] = {}
    for column in candidate_values:
        coerced = pd.to_numeric(raw[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(coerced).any():
            warnings.append(f"column {column!r} held no numeric data and was ignored")
            continue
        numeric[column] = coerced
    if not numeric:
        raise SchemaError(f"{file_path.name}: no usable numeric channel column")

    time_values: Optional[np.ndarray] = None
    time_source = "synthesised"
    sample_rate = float(config.fallback_sample_rate)
    if time_column is not None:
        prepared = _prepare_time(raw[time_column], in_ms)
        usable = prepared[np.isfinite(prepared)]
        steps = np.diff(usable) if usable.size > 1 else np.empty(0, dtype=np.float64)
        median_step = float(np.median(steps)) if steps.size else 0.0
        if median_step > 0.0:
            # Accept the column on its *typical* step, not its minimum: a logger
            # that flushed one block twice produces zero-length steps, and
            # rejecting the whole clock over those would silently throw away a
            # perfectly good time base (cleaning drops the repeats anyway).
            time_values = prepared
            time_source = "column"
            sample_rate = 1.0 / median_step
            if usable.size != prepared.size:
                warnings.append("some timestamps were missing and are treated as gaps")
            # Count repeated *values*, not zero-length steps: a duplicated block
            # is usually flushed later in the file, so the repeats are not
            # adjacent to their originals in row order.
            repeated = int(usable.size - np.unique(usable).size)
            if repeated:
                warnings.append(
                    f"time column {time_column!r} repeats {repeated} timestamp(s); "
                    "the duplicates are dropped during cleaning"
                )
            backwards = int(np.count_nonzero(steps < 0.0))
            if backwards:
                warnings.append(
                    f"time column {time_column!r} runs backwards at {backwards} position(s); "
                    "rows are sorted by time during cleaning"
                )
        else:
            warnings.append(
                f"time column {time_column!r} was unusable (median step {median_step:g} s); "
                "synthesised from the sample rate"
            )

    if time_values is None:
        time_values = np.arange(len(raw), dtype=np.float64) / sample_rate

    data = pd.DataFrame({"time": time_values})
    for column, values in numeric.items():
        data[column] = values

    bad_rows = int((~np.isfinite(data["time"])).sum())
    if bad_rows:
        data = data.dropna(subset=["time"]).reset_index(drop=True)
        warnings.append(f"dropped {bad_rows} row(s) with an unusable timestamp")

    if len(data) < MIN_USABLE_SAMPLES:
        raise SchemaError(
            f"{file_path.name}: only {len(data)} usable sample(s), need at least "
            f"{MIN_USABLE_SAMPLES}"
        )

    data = data.astype({column: "float64" for column in data.columns})
    return LoadedFrame(
        path=file_path,
        data=data,
        value_columns=tuple(numeric),
        sample_rate=sample_rate,
        time_source=time_source,
        delimiter=delimiter,
        encoding=encoding,
        warnings=tuple(warnings),
    )
