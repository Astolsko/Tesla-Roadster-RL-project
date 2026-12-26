"""The command that draws every graph of the project again."""
import json

import pandas as pd
import pytest

from rocketcar import graphs, luck, paths, plots_project
from rocketcar.data import COURSE, COURSE_PARTS
from rocketcar.paths import Run
from rocketcar.stats import wilson


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(plots_project.Project, "run", Run("project"))
    return tmp_path


def line(hits: str = "hits", **columns) -> dict:
    """One line of a measurement: how often something worked."""
    return {**columns, "episodes": 123, hits: 37, "rate": 37 / 123, **dict(zip(("low", "high"), wilson(37, 123)))}


MEASURED = {
    "Drive": [line("parked", case=case) for case in luck.CASES],
    "Wall": [line(case=f"{who}\n{where} starts", what=what) for who in ("New brain", "Drive's brain") for where in ("usual", "practice") for what in ("Gets over the wall", "Parks in the ring")],
    COURSE: [line(case=who, what=what, obstacle=part) for who in ("New brain", "Taught by the others") for what in (luck.HERE, luck.WHOLE) for part in COURSE_PARTS],
}


@pytest.mark.parametrize("level", MEASURED)
def test_drawing_again_changes_no_saved_number(folder, level):
    """Here the table beside the graph is the measurement itself, so it is read and written again."""
    table = graphs.measured(level).with_suffix(".csv")
    table.parent.mkdir()
    pd.DataFrame(MEASURED[level]).to_csv(table, index=False)
    before = table.read_bytes()
    graphs.by_luck(level)
    assert table.read_bytes() == before and table.with_suffix(".png").exists() and table.with_suffix(".pdf").exists()


def started(folder, run_id: str, table: str | None) -> None:
    (folder / run_id / "data").mkdir(parents=True)
    (folder / run_id / "meta.json").write_text(json.dumps({"level": "Drive"}))
    if table:
        (folder / run_id / "data" / f"{table}.csv").touch()


def test_every_trained_or_taught_run_is_drawn_and_no_trial(folder):
    for run_id, table in (("Drive_s1", "training_stats"), ("Taught_s1", "teaching"), ("my_own_name", "training_stats"), ("Wall_s1_never_started", None), ("trial_x", "training_stats"),
                          ("bench", "training_stats"), ("3DBall_s1", "training_stats")):
        started(folder, run_id, table)
    assert graphs.runs() == ["Drive_s1", "Taught_s1", "my_own_name"]


def test_whatever_has_results_is_drawn(folder):
    assert [job[1] for job in graphs.everything()] == ["course_plan"], "that is all there is before the first training"
    started(folder, "Drive_s1", "training_stats")
    for level in ("Drive", *luck.FLIGHTS, COURSE):
        graphs.measured(level).parent.mkdir(exist_ok=True)
        graphs.measured(level).with_suffix(".csv").touch()
    for run_id in {text.rpartition("=")[2] for runs in plots_project.RUNS.values() for text in runs}:
        Run(run_id).data.mkdir(parents=True, exist_ok=True)
        (Run(run_id).data / "eval_summary.csv").touch()
    Run("project").data.mkdir(parents=True)
    (Run("project").data / "retention.csv").touch()
    jobs = graphs.everything()
    assert {job[1] for job in jobs if job[0] is graphs.across_runs} == set(plots_project.GRAPHS)
    assert len({job[1] for job in jobs if job[0] is graphs.by_luck}) == len(luck.FLIGHTS) + 2
    assert {job[1] for job in jobs if job[0] is graphs.of_a_run} == {"Drive_s1"}
