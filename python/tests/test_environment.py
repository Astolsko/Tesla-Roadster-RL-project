"""The built app, driven from Python the way the trainer drives it. Run `make build` first."""
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

from rocketcar import quick

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "builds" / "RocketCar.app"
BINARY = APP / "Contents" / "MacOS" / "Rocket Car"
BEHAVIOR = "RocketCar?team=0"

pytestmark = pytest.mark.skipif(not APP.exists(), reason="no build: run `make build`")


@pytest.fixture(autouse=True)
def as_in_training():
    quick.install()
    yield
    quick.uninstall()


def free_port():
    """Keeps tests away from the trainer's ports and from each other, so they can run side by side."""
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@contextmanager
def environment(*args, seed=1, time_scale=20.0):
    engine = EngineConfigurationChannel()
    env = UnityEnvironment(
        file_name=str(APP), seed=seed, no_graphics=True, side_channels=[engine, StatsSideChannel()], timeout_wait=60,
        base_port=free_port(),
        additional_args=[str(a) for a in args], log_folder=str(ROOT / "logs"),
    )
    try:
        engine.set_configuration_parameters(time_scale=time_scale, capture_frame_rate=60)
        env.reset()
        yield env
    finally:
        env.close()


def fly(env, decisions, seed=0):
    """Random actions for every car. Returns everything the trainer would see, one tuple per decision."""
    rng = np.random.default_rng(seed)
    log = []
    for _ in range(decisions):
        alive, ended = env.get_steps(BEHAVIOR)
        log.append((alive.agent_id, alive.obs[0], alive.reward, ended.agent_id, ended.obs[0], ended.reward, ended.interrupted))
        actions = np.clip(rng.normal(0.2, 0.6, (len(alive), 8)), -1, 1).astype(np.float32)
        env.set_actions(BEHAVIOR, ActionTuple(continuous=actions))
        env.step()
    return [tuple(np.copy(a) for a in step) for step in log]


def identical(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for s, t in zip(a, b) for x, y in zip(s, t))


def test_brain_sees_89_numbers_and_controls_8():
    with environment("--cars", 3) as env:
        assert list(env.behavior_specs) == [BEHAVIOR]
        spec = env.behavior_specs[BEHAVIOR]
        assert [o.shape for o in spec.observation_specs] == [(89,)]
        assert spec.action_spec.continuous_size == 8
        assert spec.action_spec.discrete_size == 0
        assert len(env.get_steps(BEHAVIOR)[0]) == 3


def test_random_actions_never_produce_bad_numbers():
    cars = 20
    with environment("--cars", cars) as env:
        log = fly(env, 800)
    observations = np.concatenate([np.concatenate([step[1], step[4]]) for step in log])
    assert observations.shape[1] == 89
    assert np.isfinite(observations).all()
    assert np.abs(observations).max() <= 1.0
    rewards = np.concatenate([np.concatenate([step[2], step[5]]) for step in log])
    assert np.isfinite(rewards).all()
    assert np.abs(rewards).max() <= 1.5  # one terminal reward plus a little progress
    assert all(len(step[0]) == cars for step in log), "every car must ask for every decision"
    assert sum(len(step[3]) for step in log) > 100, "episodes must end and restart"


def test_time_scale_does_not_change_the_physics():
    def run(scale):
        with environment("--cars", 8, "--env-seed", 5, time_scale=scale) as env:
            return fly(env, 300)

    with ThreadPoolExecutor() as pool:
        slow, medium, fast = pool.map(run, (2, 10, 50))
    assert identical(slow, medium) and identical(slow, fast)


def test_the_quicker_plumbing_changes_nothing():
    def run():
        with environment("--cars", 8, "--env-seed", 5) as env:
            return fly(env, 300)

    ours = run()
    quick.uninstall()
    assert identical(ours, run())


def test_each_training_process_gets_its_own_starts():
    def first_view(seed, *args):
        with environment("--cars", 4, *args, seed=seed) as env:
            return env.get_steps(BEHAVIOR)[0].obs[0].copy()

    with ThreadPoolExecutor() as pool:
        views = [pool.submit(first_view, *launch) for launch in
                 ((1,), (1,), (2,), (1, "--env-seed", 9), (2, "--env-seed", 9))]
        one, one_again, two, fixed_one, fixed_two = (v.result() for v in views)
    assert np.array_equal(one, one_again)
    assert not np.array_equal(one, two)
    assert np.array_equal(fixed_one, fixed_two)


def run_app(*args, app=APP):
    return subprocess.run([str(app / BINARY.relative_to(APP)), "-batchmode", "-nographics", "-logFile", "-", *map(str, args)],
                          capture_output=True, text=True, timeout=60)


def test_a_mistyped_option_stops_the_app():
    result = run_app("--difficutly", 1)
    assert result.returncode == 2
    assert "Unknown option --difficutly" in result.stdout


def test_scripted_manoeuvres_pass_in_the_built_app(tmp_path):
    result = run_app("--manoeuvre", "all", "--starts", 20, "--out", tmp_path)
    assert result.returncode == 0, result.stdout[-2000:]
    rows = (tmp_path / "manoeuvres.csv").read_text().splitlines()
    assert len(rows) == 1 + 4 * 20
    assert all(row.split(",")[2] == "1" for row in rows[1:])


def test_playing_never_writes_into_the_app(tmp_path):
    """If it did, macOS would ask for access to the folder whenever the app is opened from Finder, and quitting would hang."""
    app = tmp_path / APP.name       # a copy: other tests may be training with the real one, and training does write into it
    subprocess.run(["cp", "-Rc", str(APP), str(app)], check=True)

    def contents():
        return {path: path.stat().st_mtime_ns for path in app.rglob("*")}

    before = contents()
    assert before and run_app("--screenshot", tmp_path / "window.png", "--after", 0.2, app=app).returncode == 0
    assert contents() == before
