"""Tests the brain of every level on every level, and on the course: what has it forgotten, and what can it do already?

    python -m rocketcar.retention           # or: make retention

Takes the runs listed for the retention matrix in plots_project.py and drives all of them in the current build on held-out starts of the
hardest difficulty. Writes artifacts/project/data/retention.csv and draws the graph from it.
"""
import argparse
import sys
import tempfile

import pandas as pd

from . import paths, plots_project
from .evaluate import Job, run_jobs, summarise
from .paths import Run
from .plots import Results

FIRST_SEED = 2_000_000_200      # held out like all evaluation, and used for nothing else
EPISODES = 100


def levels_to_test(runs: dict[str, str]) -> list[str]:
    """Those that the runs are about. A brain that was taught on all of them has no level of its own."""
    return [level for level in dict.fromkeys(Results(r).level for r in runs.values()) if (paths.REWARDS / f"{level}.json").exists()]


def measure(runs: dict[str, str], workers: int = 6) -> pd.DataFrame:
    """One row for each brain and level. The runs are given by the names their brains get in the graph."""
    levels = levels_to_test(runs)
    with tempfile.TemporaryDirectory(prefix="rocketcar_retention_") as scratch:
        jobs, cells = [], []
        for name, run_id in runs.items():
            run = Run(run_id)
            run.check_fit()
            for i, level in enumerate(levels):
                jobs.append(Job(str(paths.APP), str(run.final_model), level, "hard", FIRST_SEED + i, EPISODES, f"{scratch}/{run_id}_{level}.csv", step=len(jobs)))
                cells.append({"brain": name, "tested_on": level, "run": run_id})
        rates = summarise(run_jobs(jobs, workers)).set_index("step").loc[range(len(jobs)), ["episodes", "successes", "rate", "low", "high"]]
    return pd.concat([pd.DataFrame(cells), rates.reset_index(drop=True)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6, help="apps at a time; 3 beside a training")
    workers = parser.parse_args().workers
    runs = {name: run_id for name, _, run_id in (text.rpartition("=") for text in plots_project.RUNS["retention_matrix"]) if Run(run_id).final_model.exists()}
    if not runs:
        sys.exit("None of the runs listed in plots_project.py has been trained yet.")
    table = measure(runs, workers)
    out = plots_project.Project.run.data / "retention.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(plots_project.draw("retention_matrix", []))


if __name__ == "__main__":
    main()
