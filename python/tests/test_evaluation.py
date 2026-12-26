"""The evaluation of a run, with the real app. Run `make build` first."""
import json

import pandas as pd
import pytest
from short_run import STEPS

from rocketcar import evaluate, paths, retention
from rocketcar.data import REWARD_TERMS
from rocketcar.evaluate import CHECKPOINT_SEED, FINAL_SEED, TIERS, Job, run_jobs
from rocketcar.paths import Run

pytestmark = pytest.mark.skipif(not paths.APP.exists(), reason="no build: run `make build`")


def test_an_evaluation_repeats_exactly_and_counts_every_episode(trained, tmp_path):
    run, record = trained
    jobs = [Job(record["app"], str(run.final_model), "Drive", tier, CHECKPOINT_SEED + i, 30, str(tmp_path / f"{copy}_{tier}.csv"), str(tmp_path / f"{copy}_{tier}_t.csv"), STEPS)
            for copy in "ab" for i, tier in enumerate(("easy", "hard"))]
    table = run_jobs(jobs, 4)
    assert len(table) == 120
    first, second = table.iloc[:60].reset_index(drop=True), table.iloc[60:].reset_index(drop=True)
    pd.testing.assert_frame_equal(first, second)
    for tier, group in first.groupby("tier"):
        assert sorted(group["episode"]) == list(range(30))
        assert (group["difficulty"] == TIERS[tier]).all()
    assert set(first["outcome"]) <= {"success", "crash", "fall", "timeout", "flipped"}
    terms = [c for c in first if c.startswith("reward_")]
    assert set(terms) == {f"reward_{t.lower()}" for t in REWARD_TERMS}, "the app and the graphs must know the same terms"
    assert (first[terms].sum(axis=1) - first["reward"]).abs().max() < 1e-3
    traces = pd.read_csv(tmp_path / "a_easy_t.csv")
    assert traces["episode"].nunique() == 30


def test_a_port_that_is_taken_is_not_the_end(monkeypatch):
    from mlagents_envs import environment
    from mlagents_envs.exception import UnityWorkerInUseException
    tried = []

    def app(base_port, **settings):
        tried.append(base_port)
        if len(tried) < 3:
            raise UnityWorkerInUseException(0)
        return settings

    monkeypatch.setattr(environment, "UnityEnvironment", app)
    assert evaluate.start_app(file_name="x") == {"file_name": "x"} and len(tried) == 3
    tried.clear()
    with pytest.raises(UnityWorkerInUseException):
        evaluate.start_app(tries=2, file_name="x")


def test_evaluating_a_run_fills_its_folder(trained, monkeypatch):
    run, record = trained
    monkeypatch.setattr(evaluate, "CHECKPOINT_EPISODES", 10)
    monkeypatch.setattr(evaluate, "FINAL_EPISODES", 20)
    weights = json.loads((run.folder / "rewards.json").read_text())
    (run.folder / "rewards.json").write_text(json.dumps({**weights, "time": -2.0}))       # as if trained with --reward time=-2
    summary = evaluate.evaluate(run, workers=6)
    brains = json.loads((run.models / "brains.json").read_text())["brains"]
    assert len(summary) == 3 * len(brains) + 3
    assert (summary["low"] <= summary["rate"]).all() and (summary["rate"] <= summary["high"]).all()
    final, checkpoints = (pd.read_csv(run.data / f"eval_{name}.csv") for name in ("final", "checkpoints"))
    assert len(final) == 60 and len(checkpoints) == 30 * len(brains)
    assert final["env_seed"].min() == FINAL_SEED and set(final["env_seed"]).isdisjoint(checkpoints["env_seed"])
    for table in (final, checkpoints):
        assert table["reward_time"].to_numpy() == pytest.approx(-2.0 * table["time"].to_numpy() / 20.0, abs=1e-3), "paid by the weights the run was trained with"

    # With the noise of training: the same starts, driven differently, and the official results stay as they are.
    official = (run.data / "eval_summary.csv").read_bytes()
    assert list(evaluate.diagnose(run, "noise")["episodes"]) == [20, 20, 20]
    noisy = pd.read_csv(run.data / "eval_noise.csv")
    starts = ["env_seed", "episode", "start_x", "start_z", "start_heading", "goal_x", "goal_z"]
    assert noisy[starts].equals(final[starts]) and (noisy["path_length"] - final["path_length"]).abs().median() > 0.1
    monkeypatch.setattr(evaluate, "MORE_JOBS", 2)
    assert evaluate.diagnose(run, "more")["episodes"].sum() == 40
    more = pd.read_csv(run.data / "eval_more.csv")
    assert (more["tier"] == "hard").all() and set(more["env_seed"]).isdisjoint({*final["env_seed"], *checkpoints["env_seed"]}), "new starts"
    monkeypatch.setattr(evaluate, "PRACTICE_EPISODES", 15)
    assert evaluate.diagnose(run, "practice")["episodes"].sum() == 15 * (len(brains) + 2), "every brain on easy, the last one on all three"
    practice = pd.read_csv(run.data / "eval_practice.csv")
    assert (practice["practice"] == 1).all() and practice["env_seed"].max() < CHECKPOINT_SEED, "never on a start that belongs to a test"
    assert (final["practice"] == 0).all() and (checkpoints["practice"] == 0).all()
    assert (run.data / "eval_summary.csv").read_bytes() == official


def test_a_stricter_rule_judges_a_run_again_and_keeps_the_old_results(tmp_path, monkeypatch):
    run = Run("Ceiling_s1_old")
    run.folder = tmp_path
    run.data, run.meta = tmp_path / "data", tmp_path / "meta.json"
    run.data.mkdir()
    (run.data / "eval_final.csv").write_text("a tap was enough\n")
    (run.data / "system.csv").write_text("not a judgement\n")
    run.meta.write_text(json.dumps({"level": "Ceiling", "controls": paths.CONTROLS, "ended": "today", "app": "/kept/first/RocketCar.app", "app_id": "first"}))
    monkeypatch.setattr(evaluate, "keep_app", lambda: tmp_path / "kept" / "second" / "RocketCar.app")
    for _ in range(2):      # the second time there is nothing left to do
        evaluate.judge_by_today(run, "hold on for a second")
        record = json.loads(run.meta.read_text())
        assert record["app_id"] == "first", "what the run was trained in stays on record"
        assert evaluate.judge(record) == str(tmp_path / "kept" / "second" / "RocketCar.app") and record["judge"]["why"] == "hold on for a second"
        assert (run.data / "judged_by_first" / "eval_final.csv").read_text() == "a tap was enough\n"
        assert [f.name for f in run.data.glob("*.csv")] == ["system.csv"]
    assert evaluate.judge({"app": "own"}) == "own"


def test_every_brain_is_tested_on_every_level(trained, monkeypatch):
    run, _ = trained
    monkeypatch.setattr(retention, "EPISODES", 10)
    table = retention.measure({"first": run.id, "again": run.id}, workers=2)
    assert table[["brain", "tested_on", "run", "episodes"]].to_numpy().tolist() == [["first", "Drive", run.id, 10], ["again", "Drive", run.id, 10]]
    assert table["rate"].nunique() == 1, "the same starts for every brain"
    assert ((table["low"] <= table["rate"]) & (table["rate"] <= table["high"])).all()


def test_brains_of_all_ages_are_chosen_by_their_steps():
    from types import SimpleNamespace as Brain
    saved = [Brain(steps=s) for s in (0, 799_950, 1_599_900, 2_399_980, 3_200_010, 3_900_000)]
    assert [b.steps for b in evaluate.every(saved, 1.6e6)] == [0, 1_599_900, 3_200_010, 3_900_000]
    assert [b.steps for b in evaluate.every(saved[:1], 1.6e6)] == [0]
