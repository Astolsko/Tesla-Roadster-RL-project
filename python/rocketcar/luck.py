"""Can a car do it by luck? It learns that something pays only once it has done it by accident now and then.

    python -m rocketcar.luck                  # parking on the level Drive
    python -m rocketcar.luck --level Wall     # getting over the wall, by a new brain and by one that has learnt to drive
    python -m rocketcar.luck --level Slot     # by the brains of several levels: which one is the best to start from?
    python -m rocketcar.luck --level Course   # the course: which of its obstacles does a brain manage that has never seen it?

Half a minute each; writes artifacts/luck. All but the first need trained runs, listed in FLIGHTS below; those that do not exist are left out.
Nothing is trained here. On the level Drive cars start within 4 m of the goal and explore like a brand-new brain, whose answers are scattered around 0:
once with the rockets' controls of the first four runs, where 0 meant half power, and once with today's, where 0 means off.
"""
import argparse
import json
import os
import socket
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import paths
from .data import COURSE, COURSE_PARTS, brains, called
from .evaluate import CHECKPOINT_SEED, PRACTICE_SEED, Job, run_jobs
from .paths import Run
from .stats import wilson
from .style import BLUE, INK, INK_2, ORANGE, save

PARKING = "luck/parked_by_luck"
NEW = "Drive_s1"          # its first saved brain knows nothing yet
CARS, PER_CAR = 100, 4
EPISODES = CARS * PER_CAR
ROCKETS = slice(2, 7)
CASES = {
    "half power at 0": "Untrained, 0 means half power\n(controls of the first four runs)",
    "off at 0": "Untrained, 0 means rockets off\n(controls since then)",
    "hands off": "Nobody at the controls\n(checks the measurement)",
}


def answers(case: str, cars: int, dice: np.random.Generator) -> np.ndarray:
    """What a new brain tells the app: noise around 0, which ML-Agents cuts off at 3 and divides by 3."""
    if case == "hands off":
        return np.zeros((cars, 8), dtype=np.float32)
    a = np.clip(dice.standard_normal((cars, 8)), -3, 3).astype(np.float32) / 3
    if case == "half power at 0":
        a[:, ROCKETS] = (a[:, ROCKETS] + 1) / 2      # today's app fires a rocket with just this power
    return a


def measure(case: str, cars: int = CARS, per_car: int = PER_CAR, seed: int = 1) -> int:
    """How many episodes end parked. Every car plays the same number: parking is quick and giving up is not, so counting whatever ends first would flatter luck."""
    from mlagents_envs.base_env import ActionTuple
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    from . import quick
    quick.install()
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)       # Unity prints its memory settings
    with socket.socket() as s:
        s.bind(("localhost", 0))
        port = s.getsockname()[1]
    dice, played, parked = np.random.default_rng(seed), np.zeros(cars, dtype=int), 0
    with tempfile.TemporaryDirectory(prefix="rocketcar_luck_") as folder:
        only_success = Path(folder) / "rewards.json"
        only_success.write_text(json.dumps({"success": 1.0, "progress": 0.0, "landing": 0.0, "time": 0.0, "fall": 0.0, "crash": 0.0, "flipped": 0.0}))
        engine = EngineConfigurationChannel()
        env = UnityEnvironment(file_name=str(paths.APP), no_graphics=True, side_channels=[engine, StatsSideChannel()], base_port=port, timeout_wait=60, log_folder=folder,
                               additional_args=["--level", "Drive", "--cars", str(cars), "--difficulty", "0", "--practice", "1", "--env-seed", str(seed), "--rewards", str(only_success)])
        try:
            engine.set_configuration_parameters(time_scale=20.0, capture_frame_rate=60)
            env.reset()
            behavior = next(iter(env.behavior_specs))
            while True:
                waiting, ended = env.get_steps(behavior)
                for car, reward in zip(ended.agent_id, ended.reward):      # the numbers are the cars', from 0 on
                    played[car] += 1
                    parked += played[car] <= per_car and reward > 0.5
                if played.min() >= per_car:
                    return int(parked)
                if len(waiting) > 0:
                    env.set_actions(behavior, ActionTuple(continuous=answers(case, len(waiting), dice)))
                env.step()
        finally:
            env.close()


# ---- the levels in the air: does a car that only explores ever get to the decisive place?

class Flight(NamedTuple):
    parents: tuple            # the runs whose brains the level could start from
    title: str
    first: str                # the decisive step
    of: str                   # which starts still have it to do
    left: Callable            # those starts, among the logged episodes
    done: Callable            # and whether an episode did it
    setting: str
    file: str
    end: str = "Parks in the ring"


FLIGHTS = {
    "Zigzag": Flight(("Drive_s1", "Slot_s1"), "Can a car weave through the pillars by luck?", "Gets past the next row", "of the cars that have one in front of them",
                  lambda drives: drives["start_stage"] < 4, lambda drives: drives["stage"] > drives["start_stage"], "gaps of 6 m", "luck/through_the_pillars_by_luck"),
    "Loop": Flight(("Drive_s1", "Ceiling_s1", "Slot_s1"), "Can a car drive round the loop by luck?", "Gets over the top", "of the cars that have it in front of them",
                  lambda drives: drives["start_stage"] < 5, lambda drives: drives["stage"] >= 5, "flattest ramp", "luck/round_the_loop_by_luck"),
    "Wall": Flight(("Drive_s1",), "Can a car jump the wall by luck?", "Gets over the wall", "of the cars that start in front of it",
                 lambda drives: drives["start_z"] < 0, lambda drives: drives["past_wall"] == 1, "wall of 1 m", "luck/over_the_wall_by_luck"),
    "Ceiling": Flight(("Roll_s1",), "Can a car reach the marker on the ceiling by luck?", "Touches the marker", "of the cars that have not yet done so",
                 lambda drives: drives["start_stage"] == 0, lambda drives: drives["stage"] >= 1, "easiest difficulty", "luck/on_the_ceiling_by_luck"),
    "Hole": Flight(("Wall_s1", "Roll_s1"), "Can a car fly through the hole by luck?", "Flies through the hole", "of the cars that start in front of it",
                 lambda drives: drives["start_stage"] == 0, lambda drives: drives["stage"] >= 1, "widest hole", "luck/through_the_hole_by_luck"),
    "Slot": Flight(("Hole_s1", "Roll_s1"), "Can a car slip through the slot by luck?", "Gets through the slot", "of the cars that start in front of it",
                 lambda drives: drives["start_stage"] == 0, lambda drives: drives["stage"] >= 1, "highest slot", "luck/through_the_slot_by_luck"),
    "CarPark": Flight(("Slot_s1", "Hole_s1"), "Can a car get into the free bay by luck?", "Ends up in the bay", "of the cars that start more than 4 m from it",
                 lambda drives: drives["goal_distance"] > 4, lambda drives: drives["position_error"] < 2, "three free bays side by side", "luck/in_the_bay_by_luck", "Parks between its lines"),
    "Traffic": Flight(("Slot_s1", "Hole_s1"), "Can a car fly over the truck by luck?", "Flies over the truck", "of the cars that have it in front of them",
                 lambda drives: drives["start_stage"] == 0, lambda drives: drives["stage"] >= 1, "slower bus", "luck/over_the_truck_by_luck"),
}


def brain_of(run_id: str, pick: Callable) -> str:
    """The youngest or the oldest brain that a run has saved."""
    run = Run(run_id)
    files = {b.steps: str(run.models / b.file) for b in brains(run).itertuples()}
    if not files:
        sys.exit(f"This needs a brain of {run_id}, which has not been trained yet.")
    return files[pick(files)]


def trained(flight: Flight) -> list[str]:
    """Those of its possible parents that exist."""
    return [run_id for run_id in flight.parents if Run(run_id).final_model.exists()]


def by_luck(level: str) -> pd.DataFrame:
    """A new brain and those the level could start from, all as random as in training, from usual starts and from practice starts."""
    flight = FLIGHTS[level]
    known = [("New brain", brain_of(NEW, min)), *((f"{called(json.loads(Run(p).meta.read_text())['level'])}'s brain", brain_of(p, max)) for p in trained(flight))]
    cases = [(f"{who}\n{where} starts", brain, practice) for practice, where in ((0.0, "usual"), (1.0, "practice")) for who, brain in known]
    with tempfile.TemporaryDirectory(prefix="rocketcar_luck_") as folder:
        seeds = [(PRACTICE_SEED if practice else CHECKPOINT_SEED) + 500 + i for i, (_, _, practice) in enumerate(cases)]
        table = run_jobs([Job(str(paths.APP), brain, level, "easy", seed, EPISODES, f"{folder}/{i}.csv", step=i, noise=True, practice=practice)
                          for i, ((_, brain, practice), seed) in enumerate(zip(cases, seeds))], 4)
    rows = []
    for i, (name, _, _) in enumerate(cases):
        drives = table[table["step"] == i]
        for what, some, good in ((flight.first, drives[flight.left(drives)], flight.done), (flight.end, drives, lambda d: d["outcome"] == "success")):
            hits = int(good(some).sum())
            rows.append({"case": name, "what": what, "episodes": len(some), "hits": hits, "rate": hits / len(some), **dict(zip(("low", "high"), wilson(hits, len(some))))})
    return pd.DataFrame(rows)


# ---- the course: seven obstacles in a row

ON_THE_COURSE, TAUGHT = "luck/on_the_course_before_training", "Taught_s1"
HERE, WHOLE = "it starts right before the obstacle", "it starts at the start line"


def on_the_course(jobs: int = 6, each: int = 100) -> pd.DataFrame:
    """A new brain and the one that was taught by those of the small levels, neither of which has ever seen the course, both as random as in training."""
    drivers = (("New brain", brain_of(NEW, min)), ("Taught by the brains of the ten small levels", brain_of(TAUGHT, max)))
    cases = [(who, brain, practice) for who, brain in drivers for practice in (1.0, 0.0)]
    with tempfile.TemporaryDirectory(prefix="rocketcar_luck_") as folder:
        table = run_jobs([Job(str(paths.APP), brain, COURSE, "hard", (PRACTICE_SEED if practice else CHECKPOINT_SEED) + 600 + i, each, f"{folder}/{case}_{i}.csv", step=case, noise=True, practice=practice)
                          for case, (_, brain, practice) in enumerate(cases) for i in range(jobs if practice else 2)], 6)
    rows = []
    for case, (who, _, practice) in enumerate(cases):
        drives, begun = table[table["step"] == case], -1
        for part, goal in COURSE_PARTS.items():
            some = drives[drives["start_stage"].between(begun + 1, goal)] if practice else drives
            hits, begun = int((some["stage"] > goal).sum()), goal
            rows.append({"case": who, "what": HERE if practice else WHOLE, "obstacle": part, "episodes": len(some), "hits": hits, "rate": hits / len(some), **dict(zip(("low", "high"), wilson(hits, len(some))))})
    return pd.DataFrame(rows)


# ---- pictures

def draw_course(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    y = np.arange(len(COURSE_PARTS))[::-1]
    for ax, (what, part) in zip(axes, table.groupby("what", sort=False)):
        for (who, rows), colour, lift in zip(part.groupby("case", sort=False), (ORANGE, BLUE), (0.17, -0.17)):
            ax.barh(y + lift, rows["rate"], height=0.28, color=colour, zorder=2, label=who)
            ax.hlines(y + lift, rows["low"], rows["high"], color=INK, lw=1.1, zorder=3)
            for place, row in zip(y + lift, rows.itertuples()):
                ax.text(row.high + 0.012, place, f"{row.hits} of {row.episodes}", va="center", color=INK, fontsize=8.5)
        ax.set_title(f"Gets past it when {what}", loc="left", fontsize=10.5, color=INK, pad=8)
        ax.set_xlim(0, 1.16)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
    axes[0].set_yticks(y, ["Car park" if part == "Parked" else part for part in COURSE_PARTS])
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[1].legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="lower right", bbox_to_anchor=(1.02, 0.0))
    finish(fig, "What can a car do on the course before it has trained there?",
           f"Neither brain has ever seen the course. Both explore as randomly as in training. The taught one is from {TAUGHT}. Lines: 95% Wilson interval.", path, table)


def bars(ax, table: pd.DataFrame, labels: list[str]) -> None:
    y = np.arange(len(table))[::-1]
    ax.barh(y, table["rate"], height=0.5, color=BLUE, zorder=2)
    ax.hlines(y, table["low"], table["high"], color=INK, lw=1.2, zorder=3)
    for place, row in zip(y, table.itertuples()):
        ax.text(row.high + 0.012, place, f"{row.hits} of {row.episodes} ({row.rate:.1%})", va="center", color=INK, fontsize=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def finish(fig, title: str, note: str, path: Path, table: pd.DataFrame) -> None:
    fig.text(0.015, 0.955, title, va="top", weight="bold", fontsize=13, color=INK)
    fig.text(0.015, 0.03, note, va="bottom", color=INK_2, fontsize=8.5, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 0.88), w_pad=3)
    save(fig, path, table)


def draw(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.3))
    bars(ax, table.rename(columns={"parked": "hits"}), [CASES[c] for c in table["case"]])
    ax.set_xlabel("Episodes that end parked on the goal")
    finish(fig, "Can an untrained car park by luck?",
           "Drive, starts within 4 m of the goal, half of them inside the ring. Nothing is trained. A new brain answers 0 to everything, plus noise. "
           "Lines: 95% Wilson interval.", path, table)


def draw_flight(level: str, table: pd.DataFrame, path: Path) -> None:
    flight = FLIGHTS[level]
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.1 + 0.45 * table["case"].nunique()), sharey=True)
    for ax, (what, part) in zip(axes, table.groupby("what", sort=False)):
        bars(ax, part, list(part["case"]))
        ax.set_xlabel(f"{what}, {flight.of}" if what == flight.first else what)
    shown = [run_id for run_id in flight.parents if table["case"].str.startswith(called(run_id.split("_")[0]) + "'s").any()]      # runs are named after their levels
    others = f"; those that know another level are from {' and '.join(shown)}" if shown else ""
    finish(fig, flight.title, f"{called(level)}, {flight.setting}, nothing is trained. All brains explore as randomly as in training{others}. "
           "Practice starts lie anywhere along a good flight, or close to the goal. Lines: 95% Wilson interval.", path, table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", choices=("Drive", *FLIGHTS, COURSE), default="Drive")
    level = parser.parse_args().level
    if level == COURSE:
        table = on_the_course()
        draw_course(table, paths.ARTIFACTS / ON_THE_COURSE)
    elif level in FLIGHTS:
        table = by_luck(level)
        draw_flight(level, table, paths.ARTIFACTS / FLIGHTS[level].file)
    else:
        with ProcessPoolExecutor(len(CASES)) as pool:
            parked = list(pool.map(measure, CASES))
        table = pd.DataFrame([{"case": case, "episodes": EPISODES, "parked": k, "rate": k / EPISODES, **dict(zip(("low", "high"), wilson(k, EPISODES)))} for case, k in zip(CASES, parked)])
        draw(table, paths.ARTIFACTS / PARKING)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
