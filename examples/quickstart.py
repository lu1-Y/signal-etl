"""Minimal library usage: batch-process a directory and inspect the tidy tables.

Run from the repository root after ``pip install -r requirements.txt``::

    python examples/quickstart.py path/to/raw_dir path/to/out_dir
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running as a script

from signal_etl import PipelineConfig, run_directory
from signal_etl.report import write_outputs


def main(raw_dir: Path, out_dir: Path) -> None:
    config = PipelineConfig(jobs=4)
    batch = run_directory(raw_dir, config, jobs=config.jobs)

    # One row per input file: the headline table for a batch job.
    print(batch.manifest[["file", "status", "rows_in", "rows_out", "snr_raw_db", "snr_denoised_db"]])

    # One row per channel: time + spectral descriptors, raw vs denoised.
    print(batch.features.filter(regex="^(file|channel|.*dominant_freq_hz)$").head())

    written = write_outputs(batch, out_dir, config)
    for key, path in sorted(written.items()):
        print(f"{key}: {path}")


if __name__ == "__main__":
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")
    main(raw, out)
