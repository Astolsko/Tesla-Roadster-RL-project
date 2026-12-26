"""Draws every graph of the project again, from the data that the runs have saved. Nothing is trained, tested or filmed for it.

    python -m rocketcar.graphs      # or: make graphs

The same data give the same files, so it can say exactly which graphs have changed since they were last drawn. The pictures of cars
(sequence.png, crowd.png, the films and the levels of the course plan) are not graphs: the app has taken them. And live.png is only what
make monitor showed while a run was training.
"""
import argparse
import hashlib
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import bench, luck, paths, plot_course, plot_manoeuvres, plots, plots_project
from .data import COURSE

NOT_OURS = re.compile(r"3DBall|trial_|bench")      # these have graphs of their own, or none


def runs() -> list[str]:
    """Those that were trained, and those that were taught by others."""
    return sorted(meta.parent.name for meta in paths.ARTIFACTS.glob("*/meta.json")
                  if not NOT_OURS.match(meta.parent.name) and any((meta.parent / "data" / f"{name}.csv").exists() for name in ("training_stats", "teaching")))


def of_a_run(run_id: str, name: str, by: str) -> str:
    return plots.draw((run_id, name, by))[1]


def across_runs(graph: str) -> str:
    plots_project.draw(graph, plots_project.tested(graph))
    return ""


def measured(level: str) -> Path:
    """Where the measurement of luck on this level is."""
    return paths.ARTIFACTS / {"Drive": luck.PARKING, COURSE: luck.ON_THE_COURSE, **{name: flight.file for name, flight in luck.FLIGHTS.items()}}[level]


def by_luck(level: str) -> str:
    path = measured(level)
    table = pd.read_csv(path.with_suffix(".csv"), float_precision="round_trip")      # it is written again with the graph, and must not change by a digit
    if level in luck.FLIGHTS:
        luck.draw_flight(level, table, path)
    else:
        (luck.draw_course if level == COURSE else luck.draw)(table, path)
    return ""


def of_the_groundwork(which: str) -> str:
    folder = paths.ARTIFACTS / which
    if which == "3DBall_s1":
        subprocess.run([sys.executable, str(paths.ROOT / "scripts" / "plot_smoke.py"), "--out", str(folder)], check=True, cwd=paths.ROOT)
    elif which == "manoeuvres":
        plot_manoeuvres.draw_saved(folder)
    elif which == "benchmark":
        bench.draw(pd.read_csv(folder / "data" / "benchmark.csv"))
    else:
        plot_course.draw(paths.COURSE_LAYOUT, folder / "map")
    return ""


def everything() -> list[tuple]:
    """What can be drawn from the results that there are: a function and its arguments for each."""
    return [*((of_the_groundwork, which) for which in ("3DBall_s1", "manoeuvres", "benchmark", "course_plan") if which == "course_plan" or (paths.ARTIFACTS / which / "data").exists()),
            *((by_luck, level) for level in ("Drive", *luck.FLIGHTS, COURSE) if measured(level).with_suffix(".csv").exists()),
            *((across_runs, graph) for graph in plots_project.possible()),
            *((of_a_run, *job) for run_id in runs() for job in plots.possible(run_id))]


def one(job: tuple) -> tuple[str, str]:
    function, *arguments = job
    return " ".join(arguments[:2]), function(*arguments)


def pictures() -> dict[Path, str]:
    """Every graph that there is, with a fingerprint."""
    return {f: hashlib.sha1(f.read_bytes()).hexdigest() for f in paths.ARTIFACTS.glob("**/*.png") if not {"trial_a", "trial_b", "trial_c", "bench"} & set(f.parts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8, help="graphs at a time; 3 beside a training")
    args = parser.parse_args()
    before, started, jobs = pictures(), time.time(), everything()
    with ProcessPoolExecutor(args.workers) as pool:
        for name, reason in pool.map(one, jobs):
            if reason:
                print(f"no {name}: {reason}", flush=True)
    after = pictures()
    changed = [f for f in after if after[f] != before.get(f)]
    print(f"{len(jobs)} graphs drawn from saved data in {(time.time() - started) / 60:.1f} minutes. {len(changed)} are new or look different:")
    for f in changed:
        print("  ", f.relative_to(paths.ARTIFACTS))


if __name__ == "__main__":
    main()
