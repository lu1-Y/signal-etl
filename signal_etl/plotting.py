"""Optional matplotlib diagnostics.

Plotting is a debugging aid, not a dependency: when matplotlib is missing every
entry point degrades to returning ``None`` so headless batch runs and CI stay
lightweight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .features import power_spectrum
from .pipeline import BatchResult, FileResult

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    plt = None  # type: ignore[assignment]
    MATPLOTLIB_AVAILABLE = False

RAW_COLOUR = "#9aa5b1"
CLEAN_COLOUR = "#0f766e"
ACCENT_COLOUR = "#c2410c"


def plots_available() -> bool:
    return MATPLOTLIB_AVAILABLE


def plot_file(result: FileResult, path: Path) -> Optional[Path]:
    """Time-domain overlay plus a PSD comparison for the first channel."""
    if not MATPLOTLIB_AVAILABLE or not result.ok or result.primary is None:
        return None
    channel = result.primary
    fs = result.sample_rate or 1.0
    times = np.arange(channel.raw.size, dtype=np.float64) / fs

    figure, axes = plt.subplots(2, 1, figsize=(9.0, 5.6), constrained_layout=True)
    axes[0].plot(times, channel.raw, color=RAW_COLOUR, linewidth=0.7, label="raw")
    axes[0].plot(times, channel.denoised, color=CLEAN_COLOUR, linewidth=1.1, label="denoised")
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("amplitude")
    axes[0].set_title(f"{result.path.name} / {channel.name}")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.25, linewidth=0.5)

    raw_spectrum = power_spectrum(channel.raw, fs)
    clean_spectrum = power_spectrum(channel.denoised, fs)
    if raw_spectrum is not None and clean_spectrum is not None:
        axes[1].semilogy(raw_spectrum[0], np.maximum(raw_spectrum[1], 1e-16),
                         color=RAW_COLOUR, linewidth=0.8, label="raw PSD")
        axes[1].semilogy(clean_spectrum[0], np.maximum(clean_spectrum[1], 1e-16),
                         color=CLEAN_COLOUR, linewidth=1.0, label="denoised PSD")
        axes[1].set_xlabel("frequency (Hz)")
        axes[1].set_ylabel("power / Hz")
        axes[1].legend(loc="upper right", fontsize=8)
        axes[1].grid(alpha=0.25, linewidth=0.5, which="both")

    figure.canvas.draw()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def plot_batch_summary(batch: BatchResult, path: Path) -> Optional[Path]:
    """Per-file SNR before/after plus what each filter stage contributed."""
    if not MATPLOTLIB_AVAILABLE or batch.manifest.empty:
        return None
    ok_rows = batch.manifest[batch.manifest["status"] == "ok"]
    if ok_rows.empty:
        return None

    has_stages = not batch.stages.empty
    figure, axes = plt.subplots(
        1, 2 if has_stages else 1, figsize=(11.0, 4.4), constrained_layout=True, squeeze=False
    )
    left = axes[0][0]
    positions = np.arange(len(ok_rows), dtype=float)
    left.bar(positions - 0.2, ok_rows["snr_raw_db"], width=0.4, color=RAW_COLOUR, label="raw")
    left.bar(
        positions + 0.2,
        ok_rows["snr_denoised_db"],
        width=0.4,
        color=CLEAN_COLOUR,
        label="denoised",
    )
    left.set_xticks(positions)
    left.set_xticklabels(ok_rows["file"], rotation=35, ha="right", fontsize=7)
    left.set_ylabel("estimated SNR (dB)")
    left.set_title("SNR estimate per file")
    left.legend(fontsize=8)
    left.grid(axis="y", alpha=0.25, linewidth=0.5)

    if has_stages:
        right = axes[0][1]
        aggregated = (
            batch.stages.groupby(["stage", "filter"], as_index=False)["residual_rms"].mean()
        )
        labels = [f"{int(row.stage)}. {row.filter}" for row in aggregated.itertuples()]
        right.bar(range(len(aggregated)), aggregated["residual_rms"], color=ACCENT_COLOUR)
        right.set_xticks(range(len(aggregated)))
        right.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        right.set_ylabel("mean residual RMS")
        right.set_title("Energy removed per filter stage")
        right.grid(axis="y", alpha=0.25, linewidth=0.5)

    figure.canvas.draw()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path
