"""The launcher, with the real app. Run `make build` first."""
import json
import time
from pathlib import Path

import pandas as pd
import pytest
import yaml
from short_run import BUFFER, GUARD, STEPS, small_config

from rocketcar import board, paths, teach
from rocketcar.data import COURSE, REWARD_TERMS, Training
from rocketcar.evaluate import weights_of
from rocketcar.paths import Run
from rocketcar.train import resolve, reward_file, save_rewards, set_values, settings_of, train

pytestmark = pytest.mark.skipif(not paths.APP.exists(), reason="no build: run `make build`")


def test_a_run_leaves_everything_needed_to_judge_it(trained):
    run, record = trained
    assert record["stopped_because"] == "reached max_steps", run.log.read_text()[-3000:]
    meta = json.loads(run.meta.read_text())
    assert meta["cars"] == 20 and meta["seed"] == 3 and len(meta["git_commit"]) == 40 and meta["ended"]
    assert meta["reward_weights"] == json.loads((paths.REWARDS / "Drive.json").read_text())
    assert meta["config"]["behaviors"]["RocketCar"]["trainer_type"] == "ppo_diag"
    assert "/kept/" in meta["app"], "later builds must not change what this run used"
    brains = json.loads((run.models / "brains.json").read_text())["brains"]
    assert [b["steps"] for b in brains] == sorted({b["steps"] for b in brains}) and brains[0]["steps"] == 0 and len(brains) >= 4
    assert all((run.models / b["file"]).exists() for b in brains)
    assert run.final_model.read_bytes() == (run.models / brains[-1]["file"]).read_bytes()
    stats = pd.read_csv(run.data / "training_stats.csv")
    assert meta["practice"] == 0.5 and meta["patience"] == 4.0 and meta["controls"] == paths.CONTROLS
    for name in ("Environment/Cumulative Reward", "Task/Success", "Task/Reward", "Practice/Success", "Reward/Progress", "Curriculum/Difficulty"):
        assert (stats["stat"] == name).sum() >= 5, name
    assert set(board.PINNED) - set(stats["stat"]) == board.ONLY_AT_WALLS, "TensorBoard would pin empty cards"
    updates = pd.read_csv(run.data / "updates.csv")
    assert 0.7 * STEPS / BUFFER <= len(updates) <= STEPS / BUFFER
    for name in ("Diagnostics/Approx KL", "Losses/Policy Loss Signed"):
        assert (stats["stat"] == name).sum() == len(updates), name
    assert not (run.folder / "alerts.log").exists(), "nothing was wrong"
    assert len(pd.read_csv(run.data / "value_calibration.csv")) >= 5
    system = pd.read_csv(run.data / "system.csv")
    assert system["run_memory_gb"].max() > 0.3 and system["step"].max() > 0


def test_a_run_id_is_never_used_twice(trained):
    with pytest.raises(FileExistsError):
        train(small_config(), trained[0], seed=3)


def test_resuming_goes_on_where_the_run_stopped(trained):
    """Runs last: it changes the shared run."""
    run, before = trained
    stats = pd.read_csv(run.data / "training_stats.csv")
    kept = settings_of(run)
    assert kept["behaviors"] == small_config()["behaviors"] and kept["rocketcar"] == small_config()["rocketcar"], "a run knows its own settings"
    record = train(small_config(STEPS + 12_000), run, seed=3, minutes=2 * GUARD, resume=True, sample_seconds=2.0)
    assert record["stopped_because"] == "reached max_steps", run.log.read_text()[-3000:]
    assert record["final_step"] > before["final_step"] and record["app"] == before["app"]
    after = pd.read_csv(run.data / "training_stats.csv")
    pd.testing.assert_frame_equal(after.iloc[:len(stats)], stats)
    assert after["step"].iloc[len(stats)] > stats["step"].iloc[-1]
    assert record["purpose"] == "test" and record["started_unix"] == before["started_unix"] and record["git_commit"] == before["git_commit"]
    pause, = record["breaks"]
    assert pause["from_step"] == before["final_step"]
    assert record["minutes"] == pytest.approx((time.time() - record["started_unix"] - pause["resumed"] + pause["stopped"]) / 60, abs=0.1), "the break does not count"
    assert Training(run).minutes.is_monotonic_increasing
    with pytest.raises(ValueError, match="already trained"):
        train(small_config(STEPS + 24_000), run, seed=3, minutes=0.01, resume=True)


def test_an_experiment_can_change_single_reward_weights():
    original = json.loads((paths.REWARDS / "Drive.json").read_text())
    changed = json.loads(reward_file("Drive", ["crash=-0.7"]))
    assert changed == {**original, "crash": -0.7}
    with pytest.raises(KeyError, match="crahs"):
        reward_file("Drive", ["crahs=-0.7"])


def test_a_run_on_several_levels_has_weights_for_each(tmp_path):
    run = Run("several")
    run.folder = tmp_path
    originals = {level: json.loads((paths.REWARDS / f"{level}.json").read_text()) for level in ("Drive", "Slot")}
    record = save_rewards(run, ["Drive", "Slot"], ["Slot.crash=-0.6", "time=-0.4"])
    expected = {"Drive": {**originals["Drive"], "time": -0.4}, "Slot": {**originals["Slot"], "time": -0.4, "crash": -0.6}}
    assert record == {"reward_weights": {}, "reward_weights_by_level": expected}
    assert {f.stem: json.loads(f.read_text()) for f in (tmp_path / "rewards").iterdir()} == expected
    assert weights_of(run, {"level": "All", "levels": ["Drive", "Slot"]}, "Slot") == str(tmp_path / "rewards" / "Slot.json")
    assert weights_of(run, {"level": "All", "levels": ["Drive", "Slot"]}, "Wall") == "", "a level of others is paid as the app does it"
    with pytest.raises(KeyError, match="Hole"):
        save_rewards(run, ["Drive", "Slot"], ["Hole.crash=-0.6"])


@pytest.mark.parametrize("file", sorted((paths.ROOT / "configs").glob("*.yaml")), ids=lambda f: f.stem)
def test_every_level_that_is_trained_has_complete_settings(file):
    config = yaml.safe_load(file.read_text())
    assert config["rocketcar"]["level"] == file.stem
    levels = config["rocketcar"].get("levels", [file.stem])
    for level in levels:
        assert set(json.loads(reward_file(level, []))) <= {t.lower() for t in REWARD_TERMS}
    resolved = resolve(config, Run("x"), 1, "parent", False, paths.APP)
    arguments = resolved["env_settings"]["env_args"]
    assert arguments[arguments.index("--level") + 1] == ",".join(levels)
    assert Path(arguments[arguments.index("--rewards") + 1]).name == ("rewards.json" if len(levels) == 1 else "rewards")
    for name in ("practice", "patience"):
        assert ("--" + name in arguments) == (config["rocketcar"][name] > 0)
    # PPO's own settings are the same on every level, so that levels and ways of training them can be compared. Only the course looks further ahead, because a
    # drive over it takes most of a minute, and learns in smaller steps, because it begins with a brain that knows everything already.
    first = yaml.safe_load((paths.ROOT / "configs" / "Drive.yaml").read_text())["behaviors"]["RocketCar"]
    assert first["reward_signals"]["extrinsic"]["gamma"] == 0.995 and first["hyperparameters"]["learning_rate"] == 3e-4
    if file.stem == COURSE:
        first["reward_signals"]["extrinsic"]["gamma"], first["hyperparameters"]["learning_rate"] = teach.GAMMA, 1e-4
    for part in ("trainer_type", "hyperparameters", "network_settings", "reward_signals", "time_horizon"):
        assert config["behaviors"]["RocketCar"][part] == first[part], part


def test_an_app_from_before_a_level_was_renamed_is_asked_by_the_old_name(tmp_path):
    app = tmp_path / paths.APP.name
    assert paths.known_as("Hole", app) == "Hole"
    (tmp_path / "level_names.json").write_text('{"Hole": "Opening"}')
    assert paths.known_as("Hole", app) == "Opening" and paths.known_as("Slot", app) == "Slot"
    arguments = resolve(small_config(), Run("x"), 1, None, True, app)["env_settings"]["env_args"]
    assert arguments[arguments.index("--level") + 1] == "Drive"


def test_mistakes_in_the_settings_are_refused():
    config = small_config()
    with pytest.raises(KeyError, match="max_step"):
        set_values(config, ["behaviors.RocketCar.max_step=5"])
    set_values(config, ["rocketcar.cars=200"])
    with pytest.raises(ValueError, match="64"):
        resolve(config, Run("x"), 1, None, False, paths.APP)
