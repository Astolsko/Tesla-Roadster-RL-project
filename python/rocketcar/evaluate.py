"""Tests trained brains on starts that were never used in training.

    python -m rocketcar.evaluate Drive_s1
    python -m rocketcar.evaluate Drive_s1 --only noise      # a diagnosis, not a result
    python -m rocketcar.evaluate Ceiling_s1 --judge-by-today "the marker counts only after a second on the ceiling"

The brain runs in onnxruntime without any randomness and drives the same build it was trained in. Unity judges every episode
and writes one row for it. Each checkpoint plays 100 episodes per difficulty, the final brain 500.
"""
import argparse
import json
import os
import socket
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .paths import Run
from .data import COURSE, COURSE_PARTS, TIERS, levels_of, tiers_of
from .data import brains as saved_brains
from .meta import code, keep_app, now
from .stats import wilson

# From 2,000,000,000 on, seeds belong to evaluation: the app refuses to train with them and draws its starts from a range
# that training never touches. The final brain gets starts that did not help to choose it.
CHECKPOINT_SEED, FINAL_SEED = 2_000_000_000, 2_000_000_100
CHECKPOINT_EPISODES, FINAL_EPISODES = 100, 500
MORE_SEED, MORE_JOBS = 2_000_001_000, 10        # for a closer look at a good brain
PRACTICE_SEED, PRACTICE_EPISODES = 1_900_000_000, 400     # practice starts belong to training, so their seeds do too
TRIES_SEED, TRIES_JOBS, TRIES_EPISODES, TRIES_EVERY = 1_900_000_100, 4, 1000, 1.6e6     # steps between the brains that are looked at
TRIES_COLUMNS = ["step", "tier", "episode", "env_seed", "start_z", "start_rolled", "outcome", "rolled", "time"]
ZIGZAG_JOBS, PAST_THE_ZIGZAG = 3, -10.0          # how many jobs of the larger test are driven again; z of the last gate of the zigzag on the course, m
DIAGNOSES = ("noise", "more", "practice", "tries", "zigzag")
CARS = 50


@dataclass(frozen=True)
class Job:
    app: str
    brain: str
    level: str
    tier: str
    seed: int
    episodes: int
    rows: str               # CSV files that Unity writes
    traces: str = ""
    step: int = -1
    noise: bool = False     # act as randomly as in training
    rewards: str = ""       # file with the weights that the drives are paid by; empty for those inside the app
    practice: float = 0.0   # share of practice starts: never in a test, only to find out from where on the way a brain manages
    cars: int = CARS
    sights: str = ""        # .npy file for what every car sees at its first start
    recorded: int = 50      # drives whose whole path goes into the traces


def start_app(tries: int = 5, **settings):
    """Starts the app on a free port. When many start at once, two may pick the same one; then the later one takes another."""
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.exception import UnityWorkerInUseException
    for left in reversed(range(tries)):
        with socket.socket() as s:
            s.bind(("localhost", 0))
            port = s.getsockname()[1]
        try:
            return UnityEnvironment(base_port=port, **settings)
        except UnityWorkerInUseException:
            if left == 0:
                raise


def play(job: Job) -> int:
    """Lets one brain play its episodes. Returns how many ended."""
    import onnxruntime
    from mlagents_envs.base_env import ActionTuple
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    from . import quick
    quick.install()
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)       # Unity prints its memory settings; this process has nothing to say itself
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1     # several of these run side by side
    brain = onnxruntime.InferenceSession(job.brain, options, providers=["CPUExecutionProvider"])
    engine = EngineConfigurationChannel()
    arguments = ["--level", paths.known_as(job.level, job.app), "--cars", min(job.cars, job.episodes), "--difficulty", TIERS[job.tier], "--env-seed", job.seed,
                 "--episode-log", job.rows, "--episodes", job.episodes]
    if job.traces:
        arguments += ["--trace-log", job.traces, "--traces", job.recorded]
    if job.rewards:
        arguments += ["--rewards", job.rewards]
    if job.practice:
        arguments += ["--practice", job.practice]
    env = start_app(file_name=job.app, no_graphics=True, side_channels=[engine, StatsSideChannel()], timeout_wait=60,
                    additional_args=[str(a) for a in arguments], log_folder=str(Path(job.rows).parent))
    answer = "continuous_actions" if job.noise else "deterministic_continuous_actions"
    try:
        engine.set_configuration_parameters(time_scale=20.0, capture_frame_rate=60)
        env.reset()
        behavior = next(iter(env.behavior_specs))
        finished = 0
        while True:
            waiting, ended = env.get_steps(behavior)
            finished += len(ended)
            if finished >= job.episodes:      # nobody asks for another decision after this, so stepping on would wait for ever
                return finished
            if len(waiting) > 0:
                if job.sights and not Path(job.sights).exists():
                    np.save(job.sights, waiting.obs[0][np.argsort(waiting.agent_id)])
                actions = brain.run([answer], {"obs_0": waiting.obs[0]})[0]
                env.set_actions(behavior, ActionTuple(continuous=np.asarray(actions, dtype=np.float32)))
            env.step()
    finally:
        env.close()


def run_jobs(jobs: list[Job], workers: int) -> pd.DataFrame:
    """All jobs, several at a time, in one table."""
    with ProcessPoolExecutor(workers) as pool:
        for job, finished in zip(jobs, pool.map(play, jobs)):
            if finished != job.episodes:
                raise RuntimeError(f"{job}: {finished} episodes instead of {job.episodes}")
    tables = []
    for job in jobs:
        table = pd.read_csv(job.rows).sort_values("episode")
        if len(table) != job.episodes or not (table["env_seed"] == job.seed).all():
            raise RuntimeError(f"{job.rows} holds {len(table)} episodes instead of {job.episodes}")
        if "level" in table:
            table["level"] = job.level      # an older app may call it something else
        table.insert(0, "step", job.step)
        table.insert(1, "tier", job.tier)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def summarise(episodes: pd.DataFrame, each: tuple[str, ...] = ("step", "tier")) -> pd.DataFrame:
    """Success rate with its 95% interval, for each brain and difficulty."""
    rows = []
    for case, group in episodes.groupby(list(each), sort=False):
        won = group[group["outcome"] == "success"]
        low, high = wilson(len(won), len(group))
        rows.append({**dict(zip(each, case)), "episodes": len(group), "successes": len(won), "rate": len(won) / len(group), "low": low, "high": high,
                     **{name: (group["outcome"] == name).mean() for name in ("crash", "fall", "timeout", "flipped")},
                     "mean_seconds_to_goal": won["time"].mean(), "mean_reward": group["reward"].mean()})
    return pd.DataFrame(rows)


def weights_of(run: Run, meta: dict, level: str) -> str:
    """A run may have changed single weights. Its drives are paid as in its training, unless they are on another level."""
    file = run.rewards(level, several=len(levels_of(meta)) > 1)
    return str(file) if level in levels_of(meta) and file.exists() else ""


def judge(meta: dict) -> str:
    """The app that says what counts as success: the one that the run was trained in, or a later one if a rule has become stricter since."""
    return meta.get("judge", meta)["app"]


def judge_by_today(run: Run, why: str) -> None:
    """From now on the run is tested by the rules of today's app. Only for a rule that has become stricter since the training, never for one that has
    become easier. What the old rules said moves to data/judged_by_<app>/."""
    run.check_fit()
    meta = json.loads(run.meta.read_text())
    need_the_end(run, meta)
    before, app = meta.get("judge", meta)["app_id"], keep_app()
    if app.parent.name == before:
        return
    old = run.data / f"judged_by_{before}"
    old.mkdir()
    for table in run.data.glob("eval_*.csv"):
        table.rename(old / table.name)
    meta["judge"] = {"app": str(app), "app_id": app.parent.name, "since": now(), "why": why, **code()}
    run.meta.write_text(json.dumps(meta, indent=2) + "\n")


def need_the_end(run: Run, meta: dict) -> None:
    if not meta.get("ended"):
        raise RuntimeError(f"{run.id} is still training, so its final brain does not exist yet. Wait for its end, or use --only checkpoints")


def evaluate(run: Run, checkpoints: bool = True, final: bool = True, workers: int = 6) -> pd.DataFrame:
    """A run on several levels is tested on each of them. There the brains on the way are only tested on the hardest difficulty, which is what counts."""
    meta = json.loads(run.meta.read_text())
    levels = levels_of(meta)
    each, on_the_way = (("step", "tier"), tuple(TIERS)) if len(levels) == 1 else (("step", "level", "tier"), ("hard",))
    if final:
        need_the_end(run, meta)
    brains = {b.steps: run.models / b.file for b in saved_brains(run).itertuples()}
    newest = max(brains)
    results = []
    with tempfile.TemporaryDirectory(prefix="rocketcar_eval_") as scratch:
        def job(level, step, tier, seed, episodes, traces=False):
            name = f"{level}_{step}_{tier}_{seed}"
            return Job(judge(meta), str(brains[step]), level, tier, seed, episodes, f"{scratch}/{name}.csv", f"{scratch}/{name}_traces.csv" if traces else "", step=step,
                       rewards=weights_of(run, meta, level))

        if checkpoints:
            jobs = [job(level, step, tier, CHECKPOINT_SEED + i, CHECKPOINT_EPISODES) for step in brains for level in levels for i, tier in enumerate(TIERS) if tier in on_the_way]
            table = run_jobs(jobs, workers)
            table.to_csv(run.data / "eval_checkpoints.csv", index=False)
            results.append(summarise(table, each).assign(set="checkpoint"))
        if final:
            jobs = [job(level, newest, tier, FINAL_SEED + i, FINAL_EPISODES, traces=level == meta["level"]) for level in levels for i, tier in enumerate(TIERS) if tier in tiers_of(level)]
            table = run_jobs(jobs, workers)
            table.to_csv(run.data / "eval_final.csv", index=False)
            traces = [pd.read_csv(j.traces).assign(tier=j.tier, **({"level": j.level} if len(levels) > 1 else {})) for j in jobs if j.traces]
            if traces:
                pd.concat(traces, ignore_index=True).to_csv(run.data / "eval_traces.csv", index=False)
            results.append(summarise(table, each).assign(set="final"))
    summary = pd.concat(results, ignore_index=True)
    summary.to_csv(run.data / "eval_summary.csv", index=False)
    return summary


def every(brains: list, steps: float) -> list:
    """The brains closest to 0, 1, 2, 3 ... times so many steps, and the last one."""
    wanted = np.arange(0, brains[-1].steps + steps / 2, steps)
    chosen = {min(brains, key=lambda b: abs(b.steps - w)).steps: None for w in wanted} | {brains[-1].steps: None}
    return [b for b in brains if b.steps in chosen]


def diagnose(run: Run, what: str, workers: int = 6) -> pd.DataFrame:
    """Lets the final brain drive again, to explain its failures. Stored apart; no gate uses it.

    noise: the official starts, but acting as randomly as in training. If that goes much better, the brain relies on its noise.
    more:  ten times as many starts of the hardest difficulty, to see where a good brain still fails.
    practice: every brain of the run on the lowest difficulty, from starts somewhere on the way, as training has them. Shows in which order the
              parts of the way are learnt. The final brain drives on the other difficulties too, to show what it cannot do yet.
    tries: brains of all ages on the lowest difficulty, from many practice starts and as randomly as in training: what the trainer sees. On Roll
           it shows from where on the cars manage the roll, and from where on they do not even try.
    zigzag: on the course, a part of the larger test once more, with the path of every car through the zigzag: how do some come to hit a pillar?"""
    meta = json.loads(run.meta.read_text())
    need_the_end(run, meta)
    if what == "zigzag" and meta["level"] != COURSE:
        raise ValueError(f"{run.id} is not a run on the course")
    *earlier, newest = sorted(saved_brains(run).itertuples(), key=lambda b: b.steps)
    practice, tiers = what in ("practice", "tries"), [(i, tier) for i, tier in enumerate(TIERS) if tier in tiers_of(meta["level"])]
    easiest = tiers[0][1]
    drives = {"noise": [(newest, tier, FINAL_SEED + i, FINAL_EPISODES) for i, tier in tiers],
              "more": [(newest, "hard", MORE_SEED + i, FINAL_EPISODES) for i in range(MORE_JOBS)],
              "practice": [(b, easiest, PRACTICE_SEED, PRACTICE_EPISODES) for b in earlier] + [(newest, tier, PRACTICE_SEED + i, PRACTICE_EPISODES) for i, tier in tiers],
              "tries": [(b, "easy", TRIES_SEED + i, TRIES_EPISODES) for b in every([*earlier, newest], TRIES_EVERY) for i in range(TRIES_JOBS)],
              "zigzag": [(newest, "hard", MORE_SEED + i, FINAL_EPISODES) for i in range(ZIGZAG_JOBS)]}[what]
    with tempfile.TemporaryDirectory(prefix=f"rocketcar_{what}_") as scratch:
        jobs = [Job(judge(meta), str(run.models / brain.file), meta["level"], tier, seed, episodes, f"{scratch}/{brain.steps}_{seed}.csv", step=brain.steps, noise=what in ("noise", "tries"),
                    practice=float(practice), rewards=weights_of(run, meta, meta["level"]), **({"traces": f"{scratch}/{seed}_paths.csv", "recorded": episodes} if what == "zigzag" else {}))
                for brain, tier, seed, episodes in drives]
        table = run_jobs(jobs, workers)
        kept = pd.concat([through_the_zigzag(job, table) for job in jobs]) if what == "zigzag" else table[[c for c in TRIES_COLUMNS if c in table]] if what == "tries" else table
    kept.to_csv(run.data / f"eval_{what}.csv", index=False)
    return summarise(table)


def through_the_zigzag(job: Job, drives: pd.DataFrame) -> pd.DataFrame:
    """The way of each car up to the last gate of the zigzag, or to the pillar that it hit. Every second moment is enough, the last one included."""
    path = pd.read_csv(job.traces, usecols=["episode", "time", "x", "z"]).sort_values(["episode", "time"])
    path = path[path.groupby("episode")["z"].cummax() < PAST_THE_ZIGZAG]
    path = path[path.groupby("episode").cumcount(ascending=False) % 2 == 0]
    ended_there = drives[(drives["env_seed"] == job.seed) & (drives["outcome"] != "success") & (drives["stage"] <= COURSE_PARTS["Zigzag"])]
    return path.assign(hit=path["episode"].isin(ended_there["episode"]).astype(int)).round(2).assign(env_seed=job.seed)[["env_seed", "episode", "hit", "time", "x", "z"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--only", choices=("checkpoints", "final", *DIAGNOSES), help=f"{', '.join(DIAGNOSES)} only explain failures, see diagnose()")
    parser.add_argument("--judge-by-today", metavar="WHY", help="a rule has become stricter since the training: from now on test this run by today's app")
    parser.add_argument("--workers", type=int, default=min(6, (os.cpu_count() or 4) // 2 + 1))
    args = parser.parse_args()
    if args.judge_by_today:
        judge_by_today(Run(args.run), args.judge_by_today)
    if args.only in DIAGNOSES:
        summary = diagnose(Run(args.run), args.only, args.workers)
    else:
        summary = evaluate(Run(args.run), args.only != "final", args.only != "checkpoints", args.workers)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
