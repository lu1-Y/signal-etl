"""Shared fixtures for the signal_etl test suite."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from signal_etl.config import PipelineConfig
from signal_etl.pipeline import BatchResult, run_batch
from signal_etl.sample_data import Dataset, generate_dataset

DEMO_SEED = 20260130


def write_sine_csv(
    path: Path,
    *,
    sample_rate: float = 1000.0,
    seconds: float = 1.0,
    freq: float = 20.0,
    amplitude: float = 1.0,
    noise: float = 0.0,
    seed: int = 7,
    header: str = "time,accel_x",
) -> Path:
    """Write a small deterministic waveform file for loader/cleaning tests."""
    count = int(round(sample_rate * seconds))
    times = np.arange(count, dtype=np.float64) / sample_rate
    values = amplitude * np.sin(2 * math.pi * freq * times)
    if noise:
        values = values + np.random.default_rng(seed).normal(0.0, noise, size=count)
    lines = [header] if header else []
    lines += [f"{t:.6f},{v:.6f}" for t, v in zip(times, values, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def sine_csv(tmp_path: Path) -> Path:
    return write_sine_csv(tmp_path / "sine.csv", noise=0.05)


@pytest.fixture
def sine_writer():
    """Expose :func:`write_sine_csv` so tests need no cross-module import."""
    return write_sine_csv


@pytest.fixture(scope="session")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    """One generated dataset reused across the suite; 1 s records keep it fast."""
    root = tmp_path_factory.mktemp("dataset")
    return generate_dataset(root, duration_s=1.0, seed=DEMO_SEED)


@pytest.fixture(scope="session")
def dataset_paths(dataset: Dataset) -> list:
    """Absolute paths of every generated record, in scenario order."""
    return [dataset.root / entry.raw_path for entry in dataset.entries]


@pytest.fixture(scope="session")
def path_for(dataset: Dataset):
    """Resolve one generated record by its scenario stem."""

    def resolve(stem: str) -> Path:
        entry = next(item for item in dataset.entries if item.stem == stem)
        return dataset.root / entry.raw_path

    return resolve


@pytest.fixture(scope="session")
def batch(dataset_paths: list) -> BatchResult:
    """One full batch run shared by the report, CLI and evaluate tests."""
    return run_batch(dataset_paths, PipelineConfig())


@pytest.fixture
def config() -> PipelineConfig:
    return PipelineConfig()
