"""Asks the critic of a run what situations are worth.

    python -m rocketcar.critic Roll_s1_crash --steps 5.6e6
    python -m rocketcar.critic Course_s1

The critic is the half of the trainer that estimates what a situation is worth. PPO teaches the driver to go where the critic sees more
worth, so what the critic cannot tell apart, the driver cannot learn to prefer.

On the level Roll it is asked about cars that have rolled and cars that have not, and compared with what they went on to earn. All of them are upright in
the air a few metres behind the wall. On the course every critic that the run has saved is asked about the same moments of good drives, spread
over the whole way: is it worth going on from there? Writes data/critic.csv. Needs the run's folder in checkpoints/, where the trainer keeps
its networks.
"""
import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .data import COURSE, COURSE_PARTS, brains
from .evaluate import PRACTICE_SEED, Job, run_jobs, start_app
from .paths import BEHAVIOR, Run

CARS, SECONDS, DECISION, GAMMA = 200, 45, 0.06, 0.995
SEED = PRACTICE_SEED + 900
# Where the numbers used here stand among the 89 inputs, and their scales: see Observations.cs
HEIGHT, Z, UP_Y, SPIN, WHEELS = (1, 25.0), (2, 50.0), 10, (14, 14.0), 15
BEHIND, ALOFT, UPRIGHT, FULL_ROLL = (3.0, 9.0), (1.5, 7.0), 0.9, 335.0


def critic(checkpoint: Path):
    """The critic saved in a checkpoint, as a function of observations."""
    import torch
    from mlagents.trainers.settings import NetworkSettings
    from mlagents.trainers.torch_entities.networks import ValueNetwork
    from mlagents_envs.base_env import DimensionProperty, ObservationSpec, ObservationType
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["Optimizer:critic"]
    inputs = weights["network_body._body_endoder.seq_layers.0.weight"].shape
    layers = sum(name.startswith("network_body._body_endoder.") and name.endswith(".weight") for name in weights)
    spec = ObservationSpec((inputs[1],), (DimensionProperty.NONE,), ObservationType.DEFAULT, "obs_0")
    network = ValueNetwork(["extrinsic"], [spec], NetworkSettings(normalize=True, hidden_units=inputs[0], num_layers=layers))
    network.load_state_dict(weights)
    network.eval()

    def value(observations: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return network.critic_pass([torch.as_tensor(observations)])[0]["extrinsic"].numpy().ravel()
    return value


def worth(rewards: np.ndarray, cut_off: bool) -> np.ndarray:
    """What was still to come at each decision, later rewards counting less. rewards[i] follows decision i. Running out of time is no end for the
    trainer, and who goes on waiting for ever loses 0.5 for every 20 seconds."""
    waiting = -0.5 * DECISION / 20 / (1 - GAMMA)
    result, still = np.empty(len(rewards)), waiting if cut_off else 0.0
    for i in range(len(rewards) - 1, -1, -1):
        result[i] = still = rewards[i] + GAMMA * still
    return result


def watch(job: tuple[str, str, str, str, float, int]) -> pd.DataFrame:
    """Lets the brain drive for a while. One row for each decision of every drive that ended meanwhile."""
    import onnxruntime
    from mlagents_envs.base_env import ActionTuple
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    from . import quick
    app, brain, checkpoint, weights, practice, seed = job
    quick.install()
    value = critic(Path(checkpoint))
    driver = onnxruntime.InferenceSession(brain, providers=["CPUExecutionProvider"])
    engine = EngineConfigurationChannel()
    running, ended = {}, []
    with tempfile.TemporaryDirectory(prefix="rocketcar_critic_") as scratch:
        env = start_app(file_name=app, no_graphics=True, side_channels=[engine, StatsSideChannel()], timeout_wait=60, log_folder=scratch,
                        additional_args=[str(a) for a in ("--level", paths.known_as("Roll", app), "--cars", CARS, "--difficulty", 0, "--env-seed", seed, "--practice", practice, "--rewards", weights)])
        try:
            engine.set_configuration_parameters(time_scale=20.0, capture_frame_rate=60)
            env.reset()
            behavior = next(iter(env.behavior_specs))
            for _ in range(round(SECONDS / DECISION)):
                now, over = env.get_steps(behavior)
                for agent, reward, cut_off in zip(over.agent_id, over.reward, over.interrupted):
                    seen, rewards = running.pop(agent, ([], []))
                    if seen:
                        ended.append(pd.DataFrame(seen, columns=["z", "height", "up", "spin", "wheels", "critic"]).assign(drive=len(ended), worth=worth(np.array([*rewards[1:], reward]), cut_off)))
                if len(now):
                    inputs = now.obs[0]
                    values = value(inputs)
                    for agent, x, reward, v in zip(now.agent_id, inputs, now.reward, values):
                        seen, rewards = running.setdefault(agent, ([], []))
                        seen.append((x[Z[0]] * Z[1], x[HEIGHT[0]] * HEIGHT[1], x[UP_Y], x[SPIN[0]] * SPIN[1], x[WHEELS] * 4, v))
                        rewards.append(reward)
                    env.set_actions(behavior, ActionTuple(continuous=driver.run(["continuous_actions"], {"obs_0": inputs})[0].astype(np.float32)))
                env.step()
        finally:
            env.close()
    return pd.concat(ended, ignore_index=True).assign(practice=practice > 0)


def behind_the_wall(steps: pd.DataFrame) -> pd.DataFrame:
    """One row for each car that was upright in the air behind the wall: the mean of what the critic said there, and what it was worth."""
    in_the_air = steps["wheels"] == 0
    turned = (np.degrees(steps["spin"]) * DECISION * in_the_air).groupby([steps["practice"], steps["drive"]]).cumsum().abs()
    first = steps.groupby(["practice", "drive"])[["z", "up"]].transform("first")
    given = steps["practice"] & (first["z"] > BEHIND[0]) & (first["up"] > UPRIGHT)      # such practice starts have the roll behind them
    usual = ~steps["practice"]
    place = steps["z"].between(*BEHIND) & steps["height"].between(*ALOFT) & (steps["up"] > UPRIGHT) & in_the_air
    rolled = np.select([given, usual & (turned >= FULL_ROLL), usual & (turned < 90)], ["has rolled", "has rolled", "has not rolled"], "")
    cars = steps.assign(car=rolled)[place & (rolled != "")]
    return cars.groupby(["car", "practice", "drive"])[["critic", "worth"]].mean().reset_index()


def along_the_way(run: Run, apps: int = 3, cars: int = 200) -> pd.DataFrame:
    """On the course. One row for each saved critic and obstacle: what it expects on average where that obstacle is the next one."""
    meta, saved = json.loads(run.meta.read_text()), brains(run)
    if meta["level"] != COURSE:
        raise ValueError(f"{run.id} is a run on {meta['level']}, not on the course")
    with tempfile.TemporaryDirectory(prefix="rocketcar_critic_") as scratch:
        jobs = [Job(meta["app"], str(run.models / saved["file"].iloc[-1]), COURSE, "hard", SEED + 50 + i, cars, f"{scratch}/{i}.csv", practice=1.0, cars=cars, sights=f"{scratch}/{i}.npy") for i in range(apps)]
        starts = run_jobs(jobs, apps)
        seen = np.concatenate([np.load(job.sights) for job in jobs])
    if np.abs(seen[:, HEIGHT[0]] * HEIGHT[1] - starts["start_y"]).max() > 1.0:
        raise RuntimeError("what the cars saw does not belong to where they started")
    ahead = np.array(list(COURSE_PARTS))[np.searchsorted(list(COURSE_PARTS.values()), starts["start_stage"])]
    tables = []
    for step in saved["steps"]:
        expects = pd.Series(critic(run.checkpoints / BEHAVIOR / f"{BEHAVIOR}-{step}.pt")(seen)).groupby(ahead).agg(["mean", "size"])
        tables.append(pd.DataFrame({"step": step, "obstacle": list(COURSE_PARTS), "worth": expects["mean"].reindex(COURSE_PARTS).to_numpy(), "situations": expects["size"].reindex(COURSE_PARTS).to_numpy()}))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(run.data / "critic.csv", index=False)
    return table


def ask(run: Run, steps: float) -> pd.DataFrame:
    meta = json.loads(run.meta.read_text())
    if meta["level"] != "Roll":
        raise ValueError(f"{run.id} is a run on {meta['level']}; only the level Roll asks for one")
    saved = brains(run)
    brain = saved.loc[(saved["steps"] - steps).abs().idxmin()]
    checkpoint = run.checkpoints / BEHAVIOR / f"{BEHAVIOR}-{brain['steps']}.pt"
    jobs = [(meta["app"], str(run.models / brain["file"]), str(checkpoint), str(run.folder / "rewards.json"), practice, SEED + i) for i, practice in enumerate((0.0, 1.0))]
    with ProcessPoolExecutor(2) as pool:
        table = behind_the_wall(pd.concat(pool.map(watch, jobs), ignore_index=True)).assign(step=brain["steps"])
    table.to_csv(run.data / "critic.csv", index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--steps", type=float, default=5.6e6, help="on the level Roll: the brain and critic saved closest to so many steps")
    args = parser.parse_args()
    if json.loads(Run(args.run).meta.read_text())["level"] == COURSE:
        table = along_the_way(Run(args.run))
        print(table.pivot(index="step", columns="obstacle", values="worth")[list(COURSE_PARTS)].round(3).to_string())
        return
    table = ask(Run(args.run), args.steps)
    print(f"{args.run} after {table['step'].iloc[0] / 1e6:.1f}M steps, upright in the air behind the wall:")
    print(table.groupby("car").agg(cars=("drive", "size"), critic=("critic", "mean"), worth=("worth", "mean")).round(2).to_string())


if __name__ == "__main__":
    main()
