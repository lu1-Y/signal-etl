"""Deterministic synthetic dataset for the demo, examples and tests.

Real acquisition traces usually cannot be redistributed, so the project ships a
generator instead.  Each record is a rotating-machinery vibration signal built
from a known fundamental plus harmonics, then corrupted in one specific,
labelled way.  Because the clean waveform is written alongside the noisy one,
``signal-etl evaluate`` can score the pipeline against ground truth rather than
against its own opinion of itself.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

RAW_DIRNAME = "raw"
TRUTH_DIRNAME = "_truth"
MANIFEST_NAME = "_dataset.json"

# Fundamentals are chosen so that every harmonic of every channel stays inside
# the default 150 Hz low-pass passband (32/64/96 and 40/80/120 Hz).  A channel
# whose harmonics straddle the cutoff would have real signal removed by the
# filter, which measures the demo's parameter choice rather than the pipeline.
FUNDAMENTALS_HZ = (32.0, 40.0)
HARMONIC_AMPLITUDES = (1.0, 0.40, 0.18)
HARMONIC_PHASES = (0.0, 0.7, 1.3)
MODULATION_HZ = 3.0
MODULATION_DEPTH = 0.15
MAINS_HZ = 50.0
DEFAULT_SEED = 20260130


def clean_signal(times: np.ndarray, fundamental: float, phase: float = 0.0) -> np.ndarray:
    """Harmonic stack with slow amplitude modulation: the 'useful' part."""
    total = np.zeros_like(times, dtype=np.float64)
    for order, (amplitude, offset) in enumerate(
        zip(HARMONIC_AMPLITUDES, HARMONIC_PHASES, strict=True), start=1
    ):
        total += amplitude * np.sin(2 * np.pi * fundamental * order * times + offset + phase)
    envelope = 1.0 + MODULATION_DEPTH * np.sin(2 * np.pi * MODULATION_HZ * times)
    return total * envelope


@dataclass(frozen=True)
class Scenario:
    """Declarative description of one synthetic record and its defects."""

    stem: str
    label: str
    sample_rate: float
    channels: Tuple[str, ...]
    noise_sigma: Tuple[float, ...]
    defects: Tuple[str, ...] = ()
    hum_amplitude: float = 0.0
    impulses: int = 0
    dropout_gaps: int = 0
    dropout_max_length: int = 8
    long_gap: int = 0
    time_jitter: float = 0.0
    duplicate_rows: int = 0
    time_unit: str = "s"
    delimiter: str = ","
    header: bool = True
    corrupt: bool = False
    expected_status: str = "ok"
    expected_error: Optional[str] = None
    description: str = ""


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        stem="vib_01_baseline",
        label="baseline",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.30,),
        defects=("white_noise",),
        description="Reference case: harmonic signal buried in white Gaussian noise.",
    ),
    Scenario(
        stem="vib_02_mains_hum",
        label="mains hum",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.22,),
        hum_amplitude=0.30,
        defects=("white_noise", "mains_hum_50hz"),
        description="Adds 50 Hz mains pickup, removed by the notch stage.",
    ),
    Scenario(
        stem="vib_03_impulses",
        label="impulse spikes",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.25,),
        impulses=14,
        defects=("white_noise", "impulse_spikes"),
        description="Random bearing-click style impulses of 4-7x the signal amplitude.",
    ),
    Scenario(
        stem="vib_04_dropouts",
        label="short dropouts",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.28,),
        dropout_gaps=8,
        defects=("white_noise", "packet_loss"),
        description="Eight dropped-packet gaps of 2-8 samples, filled by time-aware interpolation.",
    ),
    Scenario(
        stem="vib_05_clock_jitter",
        label="clock jitter",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.28,),
        time_jitter=0.03,
        defects=("white_noise", "timestamp_jitter"),
        description="Non-uniform timestamps: resampled onto a uniform grid before filtering.",
    ),
    Scenario(
        stem="vib_06_long_gap",
        label="long gap",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.28,),
        long_gap=150,
        dropout_gaps=3,
        defects=("white_noise", "packet_loss", "long_gap"),
        description="One 150-sample outage; the report flags the interpolated span as synthetic.",
    ),
    Scenario(
        stem="vib_07_duplicate_rows",
        label="duplicate rows",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.28,),
        duplicate_rows=60,
        defects=("white_noise", "duplicate_rows"),
        description="The logger flushed one block twice, so timestamps repeat.",
    ),
    Scenario(
        stem="vib_08_millis_clock",
        label="millisecond epoch clock",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.30,),
        time_unit="ms",
        defects=("white_noise", "epoch_ms_timestamps"),
        description="Timestamps are Unix epoch milliseconds under a 'time_ms' header.",
    ),
    Scenario(
        stem="vib_09_dual_channel",
        label="dual channel",
        sample_rate=2000.0,
        channels=("vib_a", "vib_b"),
        noise_sigma=(0.25, 0.55),
        delimiter=";",
        defects=("white_noise", "multi_channel"),
        description="Semicolon-delimited two-axis export with unequal noise floors.",
    ),
    Scenario(
        stem="vib_10_headerless",
        label="header-less",
        sample_rate=1000.0,
        channels=("ch1", "ch2"),
        noise_sigma=(0.30, 0.30),
        delimiter="\t",
        header=False,
        defects=("white_noise", "no_header"),
        description="Tab-delimited dump with no header row; the first column is assumed to be time.",
    ),
    Scenario(
        stem="vib_11_corrupt_log",
        label="corrupt export",
        sample_rate=2000.0,
        channels=("accel_x",),
        noise_sigma=(0.30,),
        corrupt=True,
        defects=("non_numeric_payload"),
        expected_status="failed",
        expected_error="no usable numeric channel column",
        description="An instrument error log renamed to .csv; must fail loudly, not silently.",
    ),
    Scenario(
        stem="vib_12_low_sample_rate",
        label="config / sample-rate mismatch",
        sample_rate=200.0,
        channels=("accel_x",),
        noise_sigma=(0.30,),
        defects=("white_noise", "low_sample_rate"),
        expected_status="failed",
        expected_error="outside the usable range",
        description="fs=200 Hz puts Nyquist at 100 Hz, below the configured 150 Hz low-pass.",
    ),
)


@dataclass(frozen=True)
class DatasetEntry:
    """One generated record, with the metadata needed to evaluate it."""

    stem: str
    label: str
    description: str
    sample_rate: float
    duration_s: float
    channels: Tuple[str, ...]
    defects: Tuple[str, ...]
    expected_status: str
    expected_error: Optional[str]
    true_snr_db: Dict[str, float]
    raw_path: str
    truth_path: Optional[str]


@dataclass(frozen=True)
class Dataset:
    """A generated dataset directory plus its manifest."""

    root: Path
    entries: Tuple[DatasetEntry, ...]
    seed: int

    @property
    def raw_dir(self) -> Path:
        return self.root / RAW_DIRNAME

    @property
    def truth_dir(self) -> Path:
        return self.root / TRUTH_DIRNAME

    @classmethod
    def load(cls, root: Path | str) -> "Dataset":
        base = Path(root)
        manifest = base / MANIFEST_NAME
        if not manifest.is_file():
            raise FileNotFoundError(f"no {MANIFEST_NAME} under {base}; run 'signal-etl demo' first")
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        entries = tuple(
            DatasetEntry(
                stem=item["stem"],
                label=item["label"],
                description=item["description"],
                sample_rate=float(item["sample_rate"]),
                duration_s=float(item["duration_s"]),
                channels=tuple(item["channels"]),
                defects=tuple(item["defects"]),
                expected_status=item["expected_status"],
                expected_error=item.get("expected_error"),
                true_snr_db={k: float(v) for k, v in item["true_snr_db"].items()},
                raw_path=item["raw_path"],
                truth_path=item.get("truth_path"),
            )
            for item in payload["entries"]
        )
        return cls(root=base, entries=entries, seed=int(payload.get("seed", DEFAULT_SEED)))

    def truth_for(self, entry: DatasetEntry) -> Optional[Tuple[np.ndarray, Dict[str, np.ndarray]]]:
        """Return ``(times, {channel: clean_values})`` for one entry, if present."""
        if not entry.truth_path:
            return None
        path = self.root / entry.truth_path
        if not path.is_file():
            return None
        frame = pd.read_csv(path)
        times = frame["time"].to_numpy(dtype=np.float64)
        values = {
            str(column): frame[column].to_numpy(dtype=np.float64)
            for column in frame.columns
            if column != "time"
        }
        return times, values


def _corrupt_with_impulses(
    values: np.ndarray, rng: np.random.Generator, count: int
) -> np.ndarray:
    if count <= 0 or values.size < count + 1:
        return values
    positions = rng.choice(values.size, size=count, replace=False)
    signs = rng.choice(np.array([-1.0, 1.0]), size=count)
    magnitudes = rng.uniform(4.0, 7.0, size=count)
    out = values.copy()
    out[positions] += signs * magnitudes
    return out


def _apply_gaps(values: np.ndarray, rng: np.random.Generator, gaps: int, max_length: int) -> np.ndarray:
    if gaps <= 0 or values.size <= max_length * 2:
        return values
    out = values.copy()
    margin = max_length + 2
    for _ in range(gaps):
        start = int(rng.integers(margin, values.size - margin))
        length = int(rng.integers(2, max_length + 1))
        out[start : start + length] = np.nan
    return out


def _jitter_times(times: np.ndarray, rng: np.random.Generator, ratio: float) -> np.ndarray:
    if ratio <= 0.0:
        return times
    step = float(np.median(np.diff(times)))
    noise = rng.normal(0.0, ratio * step, size=times.size)
    jittered = times + noise
    return np.maximum.accumulate(jittered)  # keep the clock monotonic


def _true_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Ground-truth SNR of one channel, in dB.

    Dropout scenarios carry NaN where a sample never arrived.  Those samples
    are absent from the file rather than noisy, so they are excluded; folding
    them in would make the reference NaN and poison both ``_dataset.json``
    (which would then hold a bare ``NaN`` token and stop being valid JSON) and
    every evaluation statistic derived from it.
    """
    error = noisy - clean
    valid = np.isfinite(error)
    if not bool(np.any(valid)):
        return 0.0
    signal_power = float(np.mean(np.square(clean[valid])))
    noise_power = float(np.mean(np.square(error[valid])))
    if noise_power <= 0.0:
        return 120.0 if signal_power > 0.0 else 0.0
    return float(10.0 * np.log10(signal_power / noise_power))


def _format_time(times: np.ndarray, unit: str) -> np.ndarray:
    if unit == "ms":
        epoch_ms = 1_769_000_000_000.0
        return epoch_ms + times * 1000.0
    return times


def _write_scenario(
    scenario: Scenario, root: Path, duration_s: float, rng: np.random.Generator
) -> DatasetEntry:
    raw_dir = root / RAW_DIRNAME
    truth_dir = root / TRUTH_DIRNAME
    raw_dir.mkdir(parents=True, exist_ok=True)

    count = int(round(scenario.sample_rate * duration_s))
    times = np.arange(count, dtype=np.float64) / scenario.sample_rate

    clean: Dict[str, np.ndarray] = {}
    noisy: Dict[str, np.ndarray] = {}
    for index, channel in enumerate(scenario.channels):
        fundamental = FUNDAMENTALS_HZ[index % len(FUNDAMENTALS_HZ)]
        base = clean_signal(times, fundamental, phase=0.4 * index)
        clean[channel] = base
        sigma = scenario.noise_sigma[index % len(scenario.noise_sigma)]
        corrupted = base + rng.normal(0.0, sigma, size=count)
        if scenario.hum_amplitude:
            corrupted = corrupted + scenario.hum_amplitude * np.sin(
                2 * np.pi * MAINS_HZ * times + 0.3
            )
        corrupted = _corrupt_with_impulses(corrupted, rng, scenario.impulses)
        corrupted = _apply_gaps(corrupted, rng, scenario.dropout_gaps, scenario.dropout_max_length)
        noisy[channel] = corrupted

    if scenario.long_gap:
        channel = scenario.channels[0]
        start = int(count * 0.45)
        noisy[channel][start : start + scenario.long_gap] = np.nan

    true_snr: Dict[str, float] = {}
    if not scenario.corrupt:
        for channel in scenario.channels:
            true_snr[channel] = _true_snr_db(clean[channel], noisy[channel])

    truth_path: Optional[str] = None
    if not scenario.corrupt:
        truth_dir.mkdir(parents=True, exist_ok=True)
        truth_frame = pd.DataFrame({"time": times})
        for channel in scenario.channels:
            truth_frame[channel] = clean[channel]
        relative = f"{TRUTH_DIRNAME}/{scenario.stem}.csv"
        truth_frame.to_csv(root / relative, index=False, float_format="%.8g")
        truth_path = relative

    if scenario.corrupt:
        table = pd.DataFrame({"time": times, scenario.channels[0]: ["SENSOR_FAULT"] * count})
    else:
        clock = _format_time(times, scenario.time_unit)
        if scenario.time_unit == "ms":
            # Render the epoch clock as text: a generic float format would drop
            # the sub-second digits that carry the whole sample grid.
            clock = [f"{value:.3f}" for value in clock]
        table = pd.DataFrame({"time": clock})
        for channel in scenario.channels:
            table[channel] = noisy[channel]

    if scenario.duplicate_rows:
        block = table.iloc[100 : 100 + scenario.duplicate_rows]
        keep = 100 + scenario.duplicate_rows
        table = pd.concat([table.iloc[:keep], block, table.iloc[keep:]])
        table = table.reset_index(drop=True)

    if scenario.time_jitter:
        table["time"] = _jitter_times(
            table["time"].to_numpy(dtype=np.float64), rng, scenario.time_jitter
        )

    if not scenario.header:
        table.columns = [f"c{index}" for index in range(table.shape[1])]
        table.to_csv(
            raw_dir / f"{scenario.stem}.dat", sep=scenario.delimiter, index=False, header=False,
            float_format="%.8g", na_rep="",
        )
    else:
        time_header = "time_ms" if scenario.time_unit == "ms" else "time"
        table = table.rename(columns={"time": time_header})
        table.to_csv(
            raw_dir / f"{scenario.stem}.csv", sep=scenario.delimiter, index=False,
            float_format="%.8g", na_rep="",
        )

    suffix = ".csv" if scenario.header else ".dat"
    return DatasetEntry(
        stem=scenario.stem,
        label=scenario.label,
        description=scenario.description,
        sample_rate=scenario.sample_rate,
        duration_s=duration_s,
        channels=scenario.channels,
        defects=scenario.defects,
        expected_status=scenario.expected_status,
        expected_error=scenario.expected_error,
        true_snr_db=true_snr,
        raw_path=f"{RAW_DIRNAME}/{scenario.stem}{suffix}",
        truth_path=truth_path,
    )


def generate_dataset(
    root: Path | str,
    *,
    duration_s: float = 2.0,
    seed: int = DEFAULT_SEED,
    scenarios: Optional[Sequence[Scenario]] = None,
) -> Dataset:
    """Write the synthetic dataset under ``root`` and return its manifest."""
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    chosen = tuple(scenarios) if scenarios else SCENARIOS
    rng = np.random.default_rng(seed)
    entries = [_write_scenario(scenario, base, duration_s, rng) for scenario in chosen]

    payload = {
        "seed": seed,
        "duration_s": duration_s,
        "fundamentals_hz": list(FUNDAMENTALS_HZ),
        "mains_hz": MAINS_HZ,
        "entries": [asdict(entry) for entry in entries],
    }
    (base / MANIFEST_NAME).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return Dataset(root=base, entries=tuple(entries), seed=seed)
