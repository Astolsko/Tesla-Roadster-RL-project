"""Reads what a run has logged."""
import json

import numpy as np
import pandas as pd

from .paths import Run

OUTCOMES = ("Success", "Crash", "Fall", "Timeout", "Flipped")
TIERS = {"easy": 0.0, "medium": 0.5, "hard": 1.0}
COURSE = "Course"        # the full course has only one difficulty, and testing it three times would only look like more tests
LEVELS = (COURSE, "Drive", "Zigzag", "Wall", "Roll", "Loop", "Ceiling", "Hole", "Slot", "CarPark", "Traffic")      # the course first, then the small levels in the order in which the app lists them
COURSE_PARTS = {"Zigzag": 2, "Ramp": 3, "Loop": 10, "Wall": 11, "Ceiling": 12, "Hole": 13, "Slot": 14, "Parked": 15}     # its obstacles, each with the last of its goals
REWARD_TERMS = ("Success", "Centre", "Progress", "Approach", "Height", "Roll", "Align", "Contact", "Through", "Checkpoint", "Scrape", "Landing", "Time", "StartSide", "Fall", "Around", "Crash", "Flipped")
START_ENTROPY = 0.5 * np.log(2 * np.pi * np.e)    # per action, of the unit spread every new policy starts with


def tiers_of(level: str) -> list[str]:
    """The difficulties that a level is tested on."""
    return ["hard"] if level == COURSE else list(TIERS)


def called(level: str) -> str:
    """The name of a level on a graph."""
    return {"CarPark": "Car park"}.get(level, level)


def levels_of(meta: dict) -> list[str]:
    """The levels that a run was trained on, usually one, in the order of LEVELS. A config lists them in the order in which it deals them out to the cars."""
    return sorted(meta.get("levels") or [meta.get("level", "?")], key=lambda level: LEVELS.index(level) if level in LEVELS else len(LEVELS))


def training_minutes(times, meta: dict):
    """Minutes of training at these moments (Unix time). The time between a stop and the resuming does not count."""
    seconds = times - meta["started_unix"]
    for b in meta.get("breaks", ()):
        seconds = seconds - np.clip(times - b["stopped"], 0.0, b["resumed"] - b["stopped"])
    return seconds / 60.0


def without_lost_steps(rows: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """A run that was cut off goes on from its last saved brain. What it had done after that is lost, so it is left out."""
    for b in meta.get("breaks", ()):
        rows = rows[(rows["time"] > b["stopped"]) | (rows["step"] <= b["from_step"])]
    return rows


class Training:
    """Everything the trainer reported. Each table has one row per summary period, by environment steps."""

    def __init__(self, run: Run):
        self.run = run
        self.meta = json.loads(run.meta.read_text()) if run.meta.exists() else {}
        path = run.data / "training_stats.csv"
        logged = path.exists() and path.stat().st_size > 0
        rows = pd.read_csv(path) if logged else pd.DataFrame(columns=["step", "time", "stat", "mean", "std", "count", "min", "max"])
        rows = without_lost_steps(rows, self.meta).drop_duplicates(["step", "stat"], keep="last")
        self.mean, self.std, self.count, self.min, self.max = (rows.pivot(index="step", columns="stat", values=v) for v in ("mean", "std", "count", "min", "max"))
        clock = self.meta if self.meta.get("started_unix") else {"started_unix": rows["time"].min() if len(rows) else 0.0}
        self.minutes = training_minutes(rows.groupby("step")["time"].first(), clock)

    def __len__(self) -> int:
        return len(self.mean)

    def get(self, stat: str, table: str = "mean") -> pd.Series:
        """One statistic. Empty if it was never reported, as some outcomes never are."""
        values = getattr(self, table)
        return values[stat].dropna() if stat in values else pd.Series(dtype=float)

    def smooth(self, stat: str, window: int) -> pd.Series:
        """Average over the neighbouring summaries, each counting as often as it had episodes or updates."""
        values, weights = self.get(stat), self.get(stat, "count")
        def total(s): return s.rolling(window, center=True, min_periods=1).sum()
        return total(values * weights) / total(weights)

    @property
    def reward_name(self) -> str:
        """The reward of whole episodes. ML-Agents' own average also counts practice episodes, which start further on."""
        return "Task/Reward" if "Task/Reward" in self.mean else "Environment/Cumulative Reward"

    def entropy(self) -> pd.Series:
        """Per action, in nats. ML-Agents reports the average over the actions already."""
        return self.get("Policy/Entropy")


def brains(run: Run) -> pd.DataFrame:
    """The brains saved during the run, oldest first: file, steps, minutes of training."""
    path = run.models / "brains.json"
    return pd.DataFrame(json.loads(path.read_text())["brains"] if path.exists() else [], columns=["file", "steps", "minutes"])


def system(run: Run) -> pd.DataFrame:
    path = run.data / "system.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["minutes", "step", "steps_per_second", "cpu_percent", "run_cores", "run_memory_gb", "memory_used_gb", "swap_gb"])


def last(series: pd.Series, default: float = float("nan")) -> float:
    return float(series.iloc[-1]) if len(series) else default
