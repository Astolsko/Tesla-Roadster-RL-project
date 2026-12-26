"""One brain for several levels: taught by others, and tested on the course and on the levels beside it. With the real app, so run `make build` first."""
import json

import pandas as pd
import pytest

from rocketcar import critic, evaluate, paths, teach
from rocketcar.data import COURSE, COURSE_PARTS
from rocketcar.paths import Run

pytestmark = pytest.mark.skipif(not paths.APP.exists(), reason="no build: run `make build`")


def test_one_brain_is_taught_by_others(trained):
    run, record = trained
    taught = Run("All_taught")
    small = dict(steps=8, workers=3, units=32, sweeps=2, exams=1, cars=10, decisions=30, journey=40, exam_episodes=10)
    teach.teach(taught, {"Drive": run.id}, rounds=2, **small)
    meta, marks = json.loads(taught.meta.read_text()), pd.read_csv(taught.data / "teaching.csv")
    assert meta["ended"] and meta["teachers"] == {"Drive": run.id} and meta["final_step"] == marks["situations"].iloc[-1] == 2 * 2 * 10 * 30, "every car tells about every decision"
    assert marks[["round", "level", "episodes"]].to_numpy().tolist() == [[1, "Drive", 10], [2, "Drive", 10]] and list(meta["critic_explains"]) == ["Drive", COURSE]
    brains = json.loads((taught.models / "brains.json").read_text())["brains"]
    assert taught.final_model.read_bytes() == (taught.models / brains[-1]["file"]).read_bytes() and len(brains) == 2
    assert (taught.checkpoints / paths.BEHAVIOR / "checkpoint.pt").exists(), "PPO goes on from here"
    with pytest.raises(FileExistsError):
        teach.teach(taught, {"Drive": run.id}, rounds=1, **small)
    with pytest.raises(ValueError, match="not a brain of Wall"):
        teach.teach(Run("wrong"), {"Wall": run.id}, rounds=1, **small)


def test_the_course_is_tested_on_its_one_difficulty_beside_the_other_levels(trained, monkeypatch):
    """As if the run had been trained on the course with Drive beside it."""
    run, _ = trained
    monkeypatch.setattr(evaluate, "CHECKPOINT_EPISODES", 4)
    monkeypatch.setattr(evaluate, "FINAL_EPISODES", 6)
    monkeypatch.setattr(evaluate, "PRACTICE_EPISODES", 8)
    monkeypatch.setattr(run, "data", run.folder / "data_of_the_course")
    monkeypatch.setattr(run, "meta", run.folder / "meta_of_the_course.json")
    run.data.mkdir()
    run.meta.write_text(json.dumps({**json.loads((run.folder / "meta.json").read_text()), "level": COURSE, "levels": [COURSE, "Drive"]}))
    summary, brains = evaluate.evaluate(run, workers=6), json.loads((run.models / "brains.json").read_text())["brains"]
    assert set(summary["step"]) == {b["steps"] for b in brains}, "every row names the brain it is about"
    assert summary.query("set == 'final'")[["level", "tier"]].to_numpy().tolist() == [[COURSE, "hard"], ["Drive", "easy"], ["Drive", "medium"], ["Drive", "hard"]]
    assert len(summary.query("set == 'checkpoint'")) == 2 * len(brains) and set(summary.query("set == 'checkpoint'")["tier"]) == {"hard"}
    assert (pd.read_csv(run.data / "eval_final.csv").query("level == @COURSE")["stages"] == 1 + max(COURSE_PARTS.values())).all()
    assert set(pd.read_csv(run.data / "eval_traces.csv")["level"]) == {COURSE}, "nobody looks at the paths on the levels beside it"
    assert evaluate.diagnose(run, "practice")["episodes"].sum() == 8 * len(brains)
    practice = pd.read_csv(run.data / "eval_practice.csv")
    assert set(practice["level"]) == {COURSE} and practice["start_stage"].nunique() > 1, "they start anywhere on the way"
    monkeypatch.setattr(evaluate, "ZIGZAG_JOBS", 1)
    assert evaluate.diagnose(run, "zigzag")["episodes"].sum() == 6
    ways = pd.read_csv(run.data / "eval_zigzag.csv")
    assert ways["episode"].nunique() == 6 and ways["z"].max() < evaluate.PAST_THE_ZIGZAG and (ways.groupby("episode")["time"].first() < 0.2).all(), "every car from its start on, not only the first few"
    worth = critic.along_the_way(run, apps=1, cars=40)
    assert worth.groupby("step").size().tolist() == [len(COURSE_PARTS)] * len(brains) and worth["worth"].notna().sum() > 4 * len(brains), "each saved critic has judged most of the obstacles"
    assert worth.groupby("obstacle")["situations"].nunique().max() == 1, "all of them the same moments"
