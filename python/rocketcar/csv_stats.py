"""Writes every number the trainer reports to a CSV file, with its spread and count, for the graphs.

TensorBoard's own files keep only averages. The mean reward with its spread, and success rates with their episode counts,
need the rest.
"""
import csv
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from mlagents.trainers.settings import RunOptions
from mlagents.trainers.stats import StatsSummary, StatsWriter

from . import paths

COLUMNS = ["step", "time", "stat", "mean", "std", "count", "min", "max"]


class CsvWriter(StatsWriter):
    """One row per statistic and summary period. Time is in seconds since 1970."""

    def __init__(self, path: Path, resume: bool):
        path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not (resume and path.exists())
        self.file = path.open("w" if fresh else "a", newline="")
        self.rows = csv.writer(self.file)
        if fresh:
            self.rows.writerow(COLUMNS)
            self.file.flush()

    def write_stats(self, category: str, values: Dict[str, StatsSummary], step: int) -> None:
        now = round(time.time(), 2)
        for name, summary in values.items():
            if name in ("Is Training", "Step"):
                continue
            all_values = np.asarray(summary.full_dist, dtype=np.float64).ravel()
            self.rows.writerow([step, now, name, *(f"{f(all_values):.7g}" for f in (np.mean, np.std)), all_values.size,
                                f"{all_values.min():.7g}", f"{all_values.max():.7g}"])
        self.file.flush()    # the monitor reads along


def get_stats_writers(options: RunOptions) -> List[StatsWriter]:
    settings = options.checkpoint_settings
    return [CsvWriter(paths.log_folder(settings.write_path) / "training_stats.csv", settings.resume)]
