"""The graphs about one run, drawn from what it has saved in artifacts/<run id>/data.

    python -m rocketcar.plots Drive_s1

Every function draws one graph and returns exactly the numbers in it, which are saved beside the picture.
"""
import argparse
import json
import textwrap
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter
from scipy.spatial import ConvexHull

from .alerts import COLLAPSED_ENTROPY, MAX_KL
from .data import COURSE, COURSE_PARTS, OUTCOMES, REWARD_TERMS, START_ENTROPY, Training, brains, called, levels_of, system, tiers_of, training_minutes, without_lost_steps
from .paths import COURSE_LAYOUT, Run
from .style import (AQUA, BLUE, DIVERGING, INK, INK_2, MAGENTA, MARKS, ORANGE, REFERENCE, SEQUENTIAL, SHADE, YELLOW, save)

OUTCOME_COLOURS = {"success": BLUE, "crash": ORANGE, "fall": AQUA, "timeout": YELLOW, "flipped": MAGENTA}
OUTCOME_NAMES = {"success": "reached the goal", "crash": "crashed", "fall": "fell off", "timeout": "ran out of time", "flipped": "stayed on its roof"}
TIERS = ("easy", "medium", "hard")
TIER_COLOURS = dict(zip(TIERS, ("#84b9f3", "#257de0", "#0e3d7e")))      # ordered, so one hue from light to dark
GOAL_RADIUS = 2.0
CAR_WIDTH = 1.86
BAY, WITH_A_BAY = (2.9, 5.4), ("CarPark", COURSE)      # m; on these levels all of the car must stand between the lines of the bay
DECISION = 0.06         # s from one decision to the next
CEILING, CEILING_HALF_LENGTH = 12.0, 25.0      # m, on the level Ceiling
PERCENT = PercentFormatter(1.0, decimals=0)
LOSSES_EXPLAINED = ("PPO losses do not go to zero as in supervised learning, because the data changes whenever the policy does. The policy loss should stay "
                    "small and noisy. The value loss often rises while the car discovers rewards and falls as returns settle.")


class NothingToShow(Exception):
    """The run has no episodes of the kind that this graph is about."""


def wall(level: str, difficulty: float) -> float:
    """Height of the wall across the platform at z = 0, as in LevelWall of the app. 0 for none."""
    return 1.0 + 3.0 * difficulty if level in ("Wall", "Roll") else 0.0


class Opening(NamedTuple):
    """A hole in a wall across the platform at z = 0, in m."""
    middle: float          # above the floor
    width: float
    height: float
    wall: float            # how high the wall itself is
    half: float            # and half its length
    name: str


def opening(level: str, difficulty: float) -> Opening | None:
    """As in LevelHole and LevelSlot of the app."""
    if level == "Hole":
        return Opening(5.0, 9.0 - 5.6 * difficulty, 6.0 - 3.6 * difficulty, 13.0, 18.0, "hole")
    if level == "Slot":
        return Opening(7.0, 1.8 - 0.2 * difficulty, 7.0 - 2.0 * difficulty, 13.0, 18.0, "slot")
    return None


class Truck(NamedTuple):
    """The truck on the level Traffic, as in LevelTraffic of the app, in m and m/s."""
    lane: float = 2.3         # sideways from the middle of the road
    start: float = -26.0      # of its middle, before it has driven anywhere
    speed: float = 4.0
    tail: float = -5.0        # from its middle
    nose: float = 5.0
    cab: float = 2.6          # from here on it is only as high as the cab
    width: float = 2.5
    roof: float = 3.5
    cab_roof: float = 2.9
    band: float = 4.5         # above its roof, within which flying over it counts

    def at(self, seconds):
        return self.start + self.speed * seconds


TRUCK = Truck()
BUS_LANE, ROAD_HALF_WIDTH = -2.3, 4.8
BUS_START, BUS_SPEEDS, BUS_SIZE = 44.0, (6.0, 10.0), (2.5, 11.0)      # m, m/s on the easiest and the hardest difficulty, m wide and long; it comes the other way
PARKED_ROWS, BAYS, BAY, FREE_BAY, FREE_ROW, PARKED_CAR = (2.0, 8.0, 18.0, 24.0), 11, (2.9, 5.4), 6, 1, (1.86, 4.06, 1.11)      # m, on the level CarPark; the last is width, length and height


PILLAR_ROWS, PILLAR_WIDTH, PILLAR_HEIGHT, PLATFORM_HALF_WIDTH = (-16.0, -6.0, 4.0, 14.0), 1.2, 6.0, 16.0      # m, on the level Zigzag
LOOP_AT, LOOP_RADIUS, LOOP_WIDTH, LOOP_SHIFT = (-3.0, 6.0), 7.5, 4.6, 6.2      # m, on the level Loop: x and z of the middle of the way in; how far beside it the way out lies
RAMP_FOOT, RAMP_LENGTH, RAMP_WIDTH = -22.0, 7.0, 6.0      # m, on the same level


def pillars(difficulty: float) -> list[tuple[float, float]]:
    """Where they stand on the level Zigzag (x and z of their middles), as in Level.Pillars of the app: every other row is shifted by half a gap."""
    half, pitch = PLATFORM_HALF_WIDTH - 0.6, 6.0 - 2.6 * difficulty + PILLAR_WIDTH
    first = -np.floor(half / pitch) * pitch
    return [(float(x), z) for row, z in enumerate(PILLAR_ROWS) for x in np.arange(first + (row % 2) * pitch / 2, half + 1e-6, pitch)]


def parked_cars(difficulty: float) -> list[tuple[float, float]]:
    """Where they stand on the level CarPark (x and z of their middles), as in LevelCarPark of the app."""
    cars = []
    for row, z in enumerate(PARKED_ROWS):
        for bay in range(BAYS):
            if row == FREE_ROW and bay == FREE_BAY:
                continue
            x = (bay - (BAYS - 1) / 2) * BAY[0] + ((1 - difficulty) * BAY[0] * np.sign(bay - FREE_BAY) if row == FREE_ROW else 0.0)
            if abs(x) + PARKED_CAR[0] / 2 <= BAYS * BAY[0] / 2:
                cars.append((x, z))
    return cars


BODY = (1.86, 0.96, 0.21)      # m: width and height of the car, and how far the middle of its body is above its origin


def gate(level: str) -> float:
    """The held-out success on the hardest difficulty that opens the next level."""
    return 0.9 if level == "Drive" else 0.8


class Results:
    """All that a run has saved, and how to describe it."""

    def __init__(self, run_id: str):
        self.run = Run(run_id)
        self.t = Training(self.run)
        self.meta = self.t.meta
        self.level = self.meta.get("level", "?")
        self.levels = levels_of(self.meta)      # the others are practised beside it, so that nothing gets lost
        self.tiers = tiers_of(self.level)
        self.weights = self.meta.get("reward_weights") or self.meta.get("reward_weights_by_level", {}).get(self.level, {})
        self.window = 2 * (len(self.t) // 50) + 1      # summaries in the moving average
        self.brains = brains(self.run)

    def everywhere(self, name: str) -> pd.DataFrame:
        """The drives on all the levels that were practised."""
        path = self.run.data / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run `make eval RUN={self.run.id}` first")
        return pd.read_csv(path)

    def table(self, name: str) -> pd.DataFrame:
        """Only those on the level that the run is for."""
        rows = self.everywhere(name)
        return rows[rows["level"] == self.level].reset_index(drop=True) if len(self.levels) > 1 and "level" in rows else rows

    def named(self, tier: str, rest: str = "") -> str:
        """The heading of a panel about one difficulty, on a level that has more than one."""
        return ": ".join(part for part in (tier.capitalize() if len(self.tiers) > 1 else "", rest) if part)

    @property
    def gamma(self) -> float:
        """What a reward counts that comes one decision later."""
        return self.meta.get("config", {}).get("behaviors", {}).get("RocketCar", {}).get("reward_signals", {}).get("extrinsic", {}).get("gamma", 0.995)

    @property
    def test(self) -> str:
        """The final test, in a caption."""
        return "hard test" if len(self.tiers) > 1 else "test"

    def x(self, steps, by: str):
        return steps if by == "step" else self.t.minutes.reindex(steps)

    @property
    def beside(self) -> str:
        """For the captions of graphs about training: what the other cars were doing."""
        cars = self.meta.get("cars_go_to", [])
        return (f"Only about the {cars.count(self.level) / len(cars):.0%} of the cars that were on {'the course' if self.level == COURSE else called(self.level)}; the others practised "
                f"{', '.join(called(level) for level in self.levels if level != self.level)} beside them.") if len(self.levels) > 1 and cars else ""

    @property
    def practice(self) -> str:
        """For the captions of graphs about training episodes."""
        share, patience = self.meta.get("practice") or 0.0, self.meta.get("patience") or 0.0
        return " ".join([*([f"Practice episodes, which start further on, are left out; they are {share:.0%} of all."] if share else []),
                         *([f"An episode in which nothing got better for {patience:g} s was cut off and counts as out of time."] if patience else [])])

    def caption(self, *sentences: str, smoothed: bool = True) -> str:
        parts = [f"Run {self.run.id}, 1 seed."]
        if smoothed and self.window > 1:
            each = np.median(np.diff(self.t.mean.index)) if len(self.t) > 1 else 0
            parts.append(f"Thick line: average over {self.window} summaries ({self.window * each / 1e6:.2g}M steps). Faint line: every summary, not smoothed.")
        return " ".join(s for s in [*parts, *sentences] if s)


# ---- the parts every graph is made of

class Sheet:
    """A figure with its title above and its caption below."""

    def __init__(self, title: str, rows: int = 1, columns: int = 1, size=(8.0, 4.8), **kwargs):
        self.title, self.size = title, size
        self.fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False, **kwargs)
        self.axes = list(axes.ravel())

    def colour_bar(self, picture, label: str, **kwargs) -> None:
        """To the right of the last panel and as tall as it, without taking space from it."""
        bar = self.fig.colorbar(picture, cax=self.axes[-1].inset_axes([1.05, 0, 0.05, 1]), **kwargs)
        bar.outline.set_visible(False)
        bar.set_label(label, color=INK_2)

    def finish(self, r: Results, name: str, data: pd.DataFrame, caption: str, **layout) -> None:
        width, height = self.size
        text = "\n".join(textwrap.wrap(caption, int(width * 16)))
        self.fig.text(0.12 / width, 1 - 0.13 / height, self.title, va="top", weight="bold", fontsize=13, color=INK)
        self.fig.text(0.12 / width, 0.1 / height, text, va="bottom", color=INK_2, fontsize=8.5, linespacing=1.45)
        self.fig.tight_layout(rect=(0, (0.2 + 0.17 * (text.count("\n") + 1)) / height, 1, 1 - 0.42 / height), **layout)
        save(self.fig, r.run.plots / name, data)


def for_each_tier(r: Results, title: str, height: float, **kwargs) -> Sheet:
    """One panel for every difficulty of the level."""
    return Sheet(title, 1, len(r.tiers), (12.0 if len(r.tiers) > 1 else 7.6, height), **kwargs)


def heading(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10.5, color=INK, pad=8)


def millions(v, _=None) -> str:
    return f"{v / 1e6:g}M" if v else "0"


def x_axis(ax, r: Results, by: str = "step", label: bool = True) -> None:
    if by == "step":
        ax.xaxis.set_major_formatter(FuncFormatter(millions))
        ax.set_xlim(0, r.t.mean.index[-1])
    else:
        ax.set_xlim(0, r.t.minutes.iloc[-1])
    ax.locator_params(axis="x", nbins=6)
    ax.tick_params(axis="x", pad=6)      # clear of the lowest label of the y axis
    if label:
        ax.set_xlabel("Environment steps" if by == "step" else "Training time (minutes)")


def trend(ax, r: Results, stat: str, by: str = "step", colour: str = BLUE, scale: float = 1.0) -> pd.DataFrame:
    """The raw values faintly, and their moving average over them."""
    raw = r.t.get(stat) * scale
    smooth = r.t.smooth(stat, r.window) * scale
    x = r.x(raw.index, by)
    ax.plot(x, raw, color=colour, lw=0.9, alpha=0.35)
    ax.plot(x, smooth, color=colour, lw=2, solid_capstyle="round")
    return pd.DataFrame({"statistic": stat, "step": raw.index, "minutes": r.t.minutes.reindex(raw.index).round(3).values,
                         "raw": raw.values, "smoothed": smooth.values})


def limit(ax, value: float, text: str, side: str = "left", above: bool = True) -> None:
    ax.axhline(value, **REFERENCE)
    ax.annotate(text, (0 if side == "left" else 1, value), xycoords=("axes fraction", "data"), xytext=(4 if side == "left" else -4, 4 if above else -4),
                textcoords="offset points", ha=side, va="bottom" if above else "top", color=INK_2, fontsize=8.5)


def most_possible(weights: dict[str, float]) -> float | None:
    """What a perfect episode earns. Every positive term can be earned only once, except for approach: with that one there is no upper limit."""
    return None if weights.get("approach") else sum(w for w in weights.values() if w > 0)


def draw_reward(ax, r: Results, by: str = "step", spread: bool = True) -> pd.DataFrame:
    stat = r.t.reward_name
    data = trend(ax, r, stat, by)
    variance = r.t.get(stat, "std") ** 2
    std = np.sqrt(variance.rolling(r.window, center=True, min_periods=1).mean())
    data["standard_deviation"] = std.values
    if spread:
        ax.fill_between(r.x(std.index, by), data["smoothed"] - std.values, data["smoothed"] + std.values, color=BLUE, alpha=0.12, lw=0)
    if best := most_possible(r.weights):
        limit(ax, best, f"most possible: {best:g}", above=False)
    x_axis(ax, r, by)
    return data


def draw_success(ax, r: Results, by: str = "step") -> pd.DataFrame:
    data = trend(ax, r, "Task/Success", by)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PERCENT)
    x_axis(ax, r, by)
    return data


def draw_difficulty(ax, r: Results, by: str = "step") -> pd.DataFrame:
    """The average over the cars. Every process adapts its own difficulty, so there is a range."""
    mean, low, high = (r.t.get("Curriculum/Difficulty", table) for table in ("mean", "min", "max"))
    x = r.x(mean.index, by)
    ax.fill_between(x, low, high, color=BLUE, alpha=0.15, lw=0, step=None)
    ax.plot(x, mean, color=BLUE, lw=2)
    ax.set_ylim(0, 1.02)
    x_axis(ax, r, by)
    return pd.DataFrame({"statistic": "Curriculum/Difficulty", "step": mean.index, "minutes": r.t.minutes.reindex(mean.index).round(3).values,
                         "raw": mean.values, "lowest_process": low.values, "highest_process": high.values})


def draw_goals(ax, r: Results) -> pd.DataFrame:
    """How far the cars get on the course, which has only one difficulty."""
    data = trend(ax, r, "Task/Stages")
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PERCENT)
    x_axis(ax, r)
    return data


def draw_outcomes(ax, r: Results, by: str = "step", legend: bool = True) -> pd.DataFrame:
    shares = pd.DataFrame({o.lower(): r.t.get(f"Task/{o}") for o in OUTCOMES}).fillna(0.0)
    ax.stackplot(r.x(shares.index, by), *(shares[o] for o in OUTCOME_COLOURS), colors=list(OUTCOME_COLOURS.values()), edgecolor="white", lw=0.8 if len(shares) < 600 else 0.1)      # in a long run white lines would hide the colours
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(False)
    x_axis(ax, r, by)
    if legend:
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLOURS.values()]
        ax.legend(handles, list(OUTCOME_NAMES.values()), loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=5, frameon=False, fontsize=8.5,
                  handlelength=0.9, handleheight=0.9, columnspacing=1.3, handletextpad=0.5, labelcolor=INK_2)
    return shares.rename_axis("step").reset_index().assign(minutes=r.t.minutes.reindex(shares.index).round(3).values)


# statistic: title, healthy range by rule of thumb, what the axis shows at least
HEALTH = {
    "Diagnostics/Approx KL": ("KL divergence of one update", (0.0, MAX_KL), (0.0, 1.15 * MAX_KL)),
    "Diagnostics/Clip Fraction": ("Clip fraction", (0.0, 0.2), (0.0, 0.23)),
    "Policy/Entropy": ("Entropy per action (nats)", (COLLAPSED_ENTROPY, START_ENTROPY), (-1.15, 1.6)),
    "Diagnostics/Explained Variance": ("Explained variance of the value estimates", (0.5, 1.0), (0.0, 1.04)),
    "Diagnostics/Grad Norm": ("Gradient norm", None, (0.0, 0.0)),
}


def draw_health(ax, r: Results, stat: str, title: bool = True) -> pd.DataFrame:
    name, healthy, (low, high) = HEALTH[stat]
    if healthy:
        ax.axhspan(*healthy, color=SHADE, alpha=0.6, lw=0, zorder=0)
    data = trend(ax, r, stat)
    if len(data):
        ax.set_ylim(min(low, data["raw"].min() * (1.1 if data["raw"].min() < 0 else 1.0)), max(high, data["raw"].max() * 1.08))
    x_axis(ax, r)
    if title:
        heading(ax, name)
    return data


def speeds(r: Results) -> pd.DataFrame:
    """Steps per second between one update and the next, so collecting and learning are both in it."""
    u = without_lost_steps(pd.read_csv(r.run.data / "updates.csv"), r.meta)
    steps, seconds = u["step"].diff(), 60.0 * training_minutes(u["time"], {"started_unix": 0.0, **r.meta}).diff()
    pace = steps / seconds
    smooth = steps.rolling(9, center=True, min_periods=1).sum() / seconds.rolling(9, center=True, min_periods=1).sum()
    return pd.DataFrame({"statistic": "Steps per second", "step": u["step"], "raw": pace, "smoothed": smooth}).dropna()


def draw_speed(ax, r: Results) -> pd.DataFrame:
    data = speeds(r)
    ax.plot(data["step"], data["raw"], color=BLUE, lw=0.9, alpha=0.35)
    ax.plot(data["step"], data["smoothed"], color=BLUE, lw=2)
    ax.set_ylim(0, data["raw"].quantile(0.99) * 1.15 if len(data) else 1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    x_axis(ax, r)
    return data


# ---- training

def reward_curve(r: Results, by: str = "step") -> None:
    sheet = Sheet("Reward per episode")
    data = draw_reward(sheet.axes[0], r, by)
    sheet.axes[0].set_ylabel("Mean cumulative reward")
    sheet.finish(r, "reward_curve" if by == "step" else "reward_curve_wallclock", data, r.caption(
        "Band: one standard deviation of single episodes either side.", *(["The task gets harder as the car improves (see curriculum), so a standstill here need not be one in ability."] if len(r.tiers) > 1 else []),
        r.practice, r.beside))


def loss_curves(r: Results) -> None:
    sheet = Sheet("Losses", 1, 3, (12, 4.2))
    parts = []
    for ax, (stat, name) in zip(sheet.axes, (("Losses/Policy Loss Signed", "Policy loss (signed)"), ("Losses/Value Loss", "Value loss"),
                                             ("Losses/Total Loss", "Total loss (what is minimised)"))):
        parts.append(trend(ax, r, stat))
        if stat != "Losses/Value Loss":
            ax.axhline(0, color=INK_2, lw=0.8)
        else:
            ax.set_ylim(0, None)
        x_axis(ax, r)
        heading(ax, name)
    sheet.finish(r, "loss_curves", pd.concat(parts), r.caption(
        LOSSES_EXPLAINED, "Whether training has converged shows in held-out success, not here."), w_pad=2.5)


def ppo_health(r: Results) -> None:
    sheet = Sheet("Health of the PPO updates", 2, 3, (12, 6.6))
    parts = [draw_health(ax, r, stat) for ax, stat in zip(sheet.axes, HEALTH)]
    sheet.axes[5].axis("off")
    sheet.axes[5].text(0, 1, "\n\n".join(textwrap.fill(s, 50) for s in (
        "KL: how far one update moves the policy. Repeatedly above 0.05 is too fast.",
        "Clip fraction: share of the action ratios that PPO clips.",
        "Entropy: how much the policy still explores. It should fall slowly.",
        "Explained variance: 1 means the critic predicts the returns perfectly, 0 means no better than their average.",
        "Gradient norm: only sudden jumps matter. It has no healthy range of its own.")),
        va="top", color=INK_2, fontsize=9.5, linespacing=1.4, transform=sheet.axes[5].transAxes)
    sheet.finish(r, "ppo_health", pd.concat(parts), r.caption("Shaded: healthy range, by rule of thumb."), w_pad=2.0, h_pad=2.0)


def schedules(r: Results) -> None:
    sheet = Sheet("Schedules", 1, 3, (12, 3.8))
    parts = []
    for ax, (stat, name, scale) in zip(sheet.axes, (("Policy/Learning Rate", "Learning rate (× 10⁻⁴)", 1e4), ("Policy/Epsilon", "Clip range epsilon", 1.0),
                                                    ("Policy/Beta", "Entropy bonus beta (× 10⁻³)", 1e3))):
        values = r.t.get(stat)
        ax.plot(values.index, values * scale, color=BLUE, lw=2)
        ax.set_ylim(0, values.max() * scale * 1.1)
        x_axis(ax, r)
        heading(ax, name)
        parts.append(pd.DataFrame({"statistic": stat, "step": values.index, "value": values.values}))
    planned = r.meta["config"]["behaviors"]["RocketCar"]["max_steps"]
    sheet.finish(r, "schedules", pd.concat(parts), r.caption(
        f"All three fall in a straight line towards step {planned / 1e6:g}M, the planned end of the run.", smoothed=False), w_pad=2.5)


def outcomes_stacked(r: Results) -> None:
    sheet = Sheet("How episodes end", size=(8, 5.0))
    data = draw_outcomes(sheet.axes[0], r)
    sheet.axes[0].set_ylabel("Share of episodes")
    sheet.finish(r, "outcomes_stacked", data, r.caption(
        "Every summary as it was reported, not smoothed. These are training episodes: the brain still explores" + (", and the difficulty follows its success." if len(r.tiers) > 1 else "."), r.practice, r.beside, smoothed=False))


# The reward terms that pay for something else on some levels.
HERE = {"Zigzag": {"Through": "Getting past a row of pillars"}, "Loop": {"Align": "Roof turned as on the loop", "Contact": "Wheels on ramp and loop"}, "Slot": {"Align": "On its side before the slot", "Through": "Flying through the slot"},
        "CarPark": {"Align": "In line with the bay"}, "Traffic": {"Through": "Passing above the truck"}, COURSE: {"Align": "Roof where it belongs", "Contact": "Wheels on ramp, loop, ceiling"}}


def reward_components(r: Results) -> None:
    terms = [t for t in REWARD_TERMS if r.weights.get(t.lower())]
    columns = (len(terms) + 1) // 2
    sheet = Sheet("Where the reward comes from", 2, columns, (4 * columns, 6.4), sharey=True)
    names = {"Success": "Reaching the goal", "Centre": "Parking near the middle", "Progress": "Progress towards the goal", "Approach": "Approaching, retreat is free",
             "Height": "Climbing at the wall", "Roll": "Rolling over it", "Align": "Roof turned to the ceiling", "Contact": "Wheels on the ceiling", "Through": "Flying through the hole", "Checkpoint": "Getting past an obstacle", "Scrape": "Touching anything with the body", "Landing": "Wheels down at the goal", "Time": "Time used", "StartSide": "Time in front of the wall", "Fall": "Falling off",
             "Around": "Going round the wall", "Crash": "Crashing", "Flipped": "Staying on its roof", **HERE.get(r.level, {})}
    parts = []
    for ax in sheet.axes[len(terms):]:
        ax.set_visible(False)
    for ax, term in zip(sheet.axes, terms):
        parts.append(trend(ax, r, f"Reward/{term}"))
        ax.axhline(0, color=INK_2, lw=0.8)
        x_axis(ax, r)
        heading(ax, f"{names[term]} (weight {r.weights[term.lower()]:g})")
    for ax in sheet.axes[::columns]:
        ax.set_ylabel("Mean total per episode")
    sheet.finish(r, "reward_components", pd.concat(parts), r.caption("All panels share one scale, so their heights can be compared.", r.practice, r.beside), h_pad=2.0)


def value_calibration(r: Results) -> None:
    points = r.table("value_calibration")
    last, gamma = points["step"].max(), r.gamma
    phases = {"First tenth of training": (0.0, 0.1), "Middle": (0.45, 0.55), "Last tenth": (0.9, 1.0)}
    sheet = Sheet("What the critic expects, and what really follows", 1, 3, (12, 5.2), sharex=True, sharey=True)
    low, high = np.floor(points[["predicted", "actual"]].quantile(0.002).min() * 2) / 2, np.ceil(points[["predicted", "actual"]].quantile(0.998).max() * 2) / 2
    parts = []
    for ax, (name, (start, end)) in zip(sheet.axes, phases.items()):
        part = points[(points["step"] >= start * last) & (points["step"] <= end * last)]
        ax.hexbin(part["predicted"], part["actual"], gridsize=34, extent=(low, high, low, high), cmap=SEQUENTIAL, bins="log", mincnt=1, lw=0.2, zorder=2)
        ax.plot([low, high], [low, high], **{**REFERENCE, "zorder": 3})
        bins = part.groupby(pd.cut(part["predicted"], np.linspace(low, high, 13)), observed=True)
        average = bins[["predicted", "actual"]].mean()[bins.size() >= 20]
        ax.plot(average["predicted"], average["actual"], color=ORANGE, lw=2, marker="o", ms=6, mec="white", mew=1, zorder=4)
        ax.set(xlim=(low, high), ylim=(low, high), aspect="equal", xlabel="Predicted return")
        ax.grid(True, axis="both")
        heading(ax, f"{name} ({len(part):,} steps)")
        parts.append(part.assign(phase=name))
    sheet.axes[0].set_ylabel("Actual return")
    sheet.axes[0].annotate("perfect", (high, high), xytext=(-6, -20), textcoords="offset points", ha="right", color=INK_2, fontsize=8.5)
    sheet.finish(r, "value_calibration", pd.concat(parts), r.caption(
        "Each point is one randomly chosen step of a finished episode; darker means more of them. Orange: average outcome for each predicted value; it should lie on the "
        f"dashed line. The return is the discounted reward (gamma {gamma:g}) to the end of the episode. Episodes that ran out of time are left out, because their reward was cut off.",
        smoothed=False), w_pad=2.0)


def for_each_level(r: Results, title: str) -> tuple[Sheet, dict]:
    """A small panel for every level of the run, the one it is for first. The last place is left for a legend."""
    order = [r.level, *(level for level in r.levels if level != r.level)]
    columns = 4
    rows = -(-(len(order) + 1) // columns)
    sheet = Sheet(title, rows, columns, (12.5, 1.3 + 2.35 * rows), sharex=True, sharey=True)
    for ax in sheet.axes[len(order):]:
        ax.axis("off")
    for ax, level in zip(sheet.axes, order):
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PERCENT)
        ax.tick_params(labelbottom=True)
        heading(ax, "The course" if level == COURSE else called(level))
    return sheet, dict(zip(order, sheet.axes))


def success_of_each_level(r: Results) -> None:
    sheet, panels = for_each_level(r, "Success in training, level by level")
    lines, parts = (("Success", BLUE, 2.0, "whole episodes"), ("Practice Success", ORANGE, 2.0, "practice, from further on"), ("Difficulty", INK_2, 1.2, "difficulty")), []
    for level, ax in panels.items():
        for what, colour, width, _ in lines:
            if what == "Difficulty" and level == COURSE:
                continue        # it has only one
            values = r.t.smooth(f"{level}/{what}", r.window)
            ax.plot(values.index, values, color=colour, lw=width)
            parts.append(pd.DataFrame({"level": level, "statistic": what, "step": values.index, "smoothed": values.values, "raw": r.t.get(f"{level}/{what}").values}))
        x_axis(ax, r, label=False)
    sheet.axes[len(panels)].legend([Line2D([], [], color=c, lw=w) for _, c, w, _ in lines], [name for *_, name in lines], frameon=False, fontsize=9.5, labelcolor=INK_2, loc="upper left")
    sheet.finish(r, "curriculum", pd.concat(parts), r.caption(f"Averages over {r.window} summaries, by environment steps. The cars still explore, and on the small levels the difficulty follows their success.", smoothed=False), h_pad=1.5)


def obstacles_in_training(r: Results) -> None:
    """On the course: at which obstacle is the brain still weak?"""
    parts = [part for part in COURSE_PARTS if len(r.t.get(f"Whole Way/{part}"))]
    if not parts:
        raise NothingToShow("only the course has several obstacles")
    sheet = Sheet("The obstacles of the course in training", 2, 4, (12.5, 6.2), sharex=True, sharey=True)
    rows = []
    for ax, part in zip(sheet.axes, parts):
        for group, colour in (("From Here", ORANGE), ("Whole Way", BLUE)):
            rows.append(trend(ax, r, f"{group}/{part}", colour=colour))
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(PERCENT)
        ax.tick_params(labelbottom=True)
        x_axis(ax, r, label=False)
        heading(ax, "Parked in the bay" if part == "Parked" else f"Past the {part.lower()}")
    sheet.axes[-1].legend([Line2D([], [], color=c, lw=2) for c in (ORANGE, BLUE)], ["when it starts right before it", "when it starts at the start line"], frameon=False, fontsize=9, labelcolor=INK_2,
                          loc="lower right", bbox_to_anchor=(1.02, 1.08), ncols=1)
    sheet.finish(r, "obstacles_in_training", pd.concat(rows), r.caption("Orange: how good the brain is at just this obstacle. Blue: how many drives from the start line get past it, so past all those before it too. The cars still explore."), h_pad=1.5)


def curriculum(r: Results) -> None:
    if len(r.levels) > 1:
        return success_of_each_level(r)
    sheet = Sheet("Difficulty follows success", 2, 1, (8, 6.4), sharex=True)
    top, bottom = sheet.axes
    parts = [draw_success(top, r)]
    if r.practice:
        parts.append(trend(top, r, "Practice/Success", colour=ORANGE))
        top.legend([Line2D([], [], color=c, lw=2) for c in (BLUE, ORANGE)], ["whole episodes", "practice, from further on"], frameon=False, fontsize=9, labelcolor=INK_2,
                   loc="lower right", bbox_to_anchor=(1.01, 0.98), ncols=2)
    top.set_xlabel("")
    limit(top, 0.8, "above 80%: harder", "right")
    limit(top, 0.4, "below 40%: easier", "right", above=False)
    heading(top, "Success in training")
    parts.append(draw_difficulty(bottom, r))
    heading(bottom, "Difficulty (0 = easiest, 1 = hardest)")
    sheet.finish(r, "curriculum", pd.concat(parts), r.caption(
        "Each process looks at its own last 200 whole episodes and changes its difficulty by 0.1. Lower panel: average, and the range between the processes, neither smoothed."), h_pad=1.5)


def throughput(r: Results) -> None:
    sheet = Sheet("Speed and load", 1, 3, (12, 4.2))
    pace, load, memory = sheet.axes
    parts = [draw_speed(pace, r)]
    heading(pace, "Steps per second")
    s = system(r.run)
    s = s[s["step"] > 0]
    cores = r.meta.get("machine", {}).get("cores", 10)
    for ax, lines in ((load, {"whole Mac": s["cpu_percent"], "this run": 100 * s["run_cores"] / cores}),
                      (memory, {"this run": s["run_memory_gb"], "swap (whole Mac)": s["swap_gb"]})):
        for (name, values), colour in zip(lines.items(), (BLUE, ORANGE)):
            ax.plot(s["step"], values, color=colour, lw=2, label=name)
            parts.append(pd.DataFrame({"statistic": f"{'CPU' if ax is load else 'Memory'}, {name}", "step": s["step"], "raw": values}))
        ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper right", ncols=2)
        x_axis(ax, r)
    load.set_ylim(0, 100)
    load.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    heading(load, f"CPU, of all {cores} cores")
    memory.set_ylim(0, max(4.0, 1.35 * max(s["run_memory_gb"].max(), s["swap_gb"].max())) if len(s) else 1)
    heading(memory, "Memory (GB)")
    sheet.finish(r, "throughput", pd.concat(parts), r.caption(
        f"{r.meta['processes']} Unity processes with {r.meta['cars_per_process']} cars each. Speed: from one update to the next (faint) and averaged over nine updates (thick). "
        "CPU and memory: every 30 seconds, not smoothed.", smoothed=False), w_pad=2.5)


def dashboard(r: Results, name: str = "dashboard") -> None:
    sheet = Sheet(f"{r.run.id}: {called(r.level)}, {r.meta.get('cars', '?')} cars", 3, 3, (15, 10.5))
    reward, outcomes, held_out, difficulty, success, value, kl, entropy, explained = sheet.axes
    parts = [draw_reward(reward, r, spread=False), draw_success(success, r), draw_goals(difficulty, r) if r.level == COURSE else draw_difficulty(difficulty, r)]
    heading(reward, "Reward per episode")
    heading(success, "Success in training")
    heading(difficulty, "Goals reached in a drive from the start line" if r.level == COURSE else "Difficulty")
    shares = draw_outcomes(outcomes, r, legend=False)
    heading(outcomes, "How episodes end")
    outcomes.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLOURS.values()], list(OUTCOME_COLOURS), loc="upper center", bbox_to_anchor=(0.5, -0.16),
                    ncols=5, frameon=False, fontsize=8.5, handlelength=0.9, handleheight=0.9, columnspacing=1.2, handletextpad=0.5, labelcolor=INK_2)
    outcomes.set_xlabel("")
    parts.append(shares.melt(["step", "minutes"], var_name="statistic", value_name="raw"))
    if (r.run.data / "eval_summary.csv").exists():
        points = r.table("eval_summary").query("set == 'checkpoint'")
        for tier in r.tiers:
            mine = points[points["tier"] == tier].sort_values("step")
            held_out.plot(mine["step"], mine["rate"], color=TIER_COLOURS[tier], lw=2, marker="o", ms=5, mec="white", mew=0.8, label=tier if len(r.tiers) > 1 else "the course")
        several = len(r.levels) > 1
        if several:
            others = r.everywhere("eval_summary").query("set == 'checkpoint' and tier == 'hard' and level != @r.level").groupby("step")["rate"].mean()
            held_out.plot(others.index, others, color=ORANGE, lw=2, label="the small levels, average")
            parts.append(pd.DataFrame({"statistic": "Held-out success, average of the small levels", "step": others.index, "raw": others.values}))
        late = points.query("rate < 0.2")["step"].max() > (0.5 if several else 0.3) * points["step"].max()
        held_out.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="center left" if late else "lower right", ncols=1 if late or several else 3)     # beside or below the curves
        held_out.set_ylim(0, 1.02)
        held_out.yaxis.set_major_formatter(PERCENT)
        x_axis(held_out, r)
        heading(held_out, f"Held-out success ({points['episodes'].iloc[0]} episodes per point)")
        parts.append(points.assign(statistic="Held-out success, " + points["tier"], raw=points["rate"])[["statistic", "step", "raw", "low", "high"]])
    else:
        parts.append(draw_speed(held_out, r))
        heading(held_out, "Steps per second")
    parts.append(trend(value, r, "Losses/Value Loss"))
    value.set_ylim(0, None)
    x_axis(value, r)
    heading(value, "Value loss")
    parts += [draw_health(ax, r, stat) for ax, stat in ((kl, "Diagnostics/Approx KL"), (entropy, "Policy/Entropy"), (explained, "Diagnostics/Explained Variance"))]
    pace = speeds(r)
    minutes = r.t.minutes.iloc[-1]
    sheet.finish(r, name, pd.concat(parts), r.caption(
        f"{r.t.mean.index[-1] / 1e6:.2f}M steps in {minutes:.1f} minutes, {pace['smoothed'].median():,.0f} steps per second. Shaded: healthy range, by rule of thumb.", LOSSES_EXPLAINED, r.practice, r.beside),
        h_pad=1.6, w_pad=1.8)


# ---- evaluation

def held_out_caption(r: Results, *sentences: str) -> str:
    return r.caption("Held-out starts, never used in training; the brain acts without randomness.", *sentences, smoothed=False)


def held_out_on_every_level(r: Results, by: str) -> None:
    points = r.everywhere("eval_summary").query("set == 'checkpoint' and tier == 'hard'").merge(r.brains.rename(columns={"steps": "step"})[["step", "minutes"]], on="step")
    sheet, panels = for_each_level(r, "Held-out success on every level as training goes on")
    for level, ax in panels.items():
        mine = points[points["level"] == level].sort_values("step")
        x = mine["step" if by == "step" else "minutes"]
        ax.fill_between(x, mine["low"], mine["high"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(x, mine["rate"], color=BLUE, lw=2, marker="o", ms=4, mec="white", mew=0.7, clip_on=False)
        ax.axhline(gate(level), **REFERENCE)
        x_axis(ax, r, by, label=False)
    sheet.axes[len(panels)].legend([Line2D([], [], color=BLUE, lw=2, marker="o", ms=4), Line2D([], [], **REFERENCE)], ["held-out success, hardest difficulty", "needed to pass the level"], frameon=False,
                                   fontsize=9.5, labelcolor=INK_2, loc="upper left")
    sheet.finish(r, "eval_success_vs_steps" if by == "step" else "eval_success_wallclock", points, held_out_caption(
        r, f"{points['episodes'].iloc[0]} episodes for each brain and level. {'By environment steps' if by == 'step' else 'By minutes of training'}. Band: 95% Wilson interval. Not smoothed."), h_pad=1.5)


def eval_success_vs_steps(r: Results, by: str = "step") -> None:
    if len(r.levels) > 1:
        return held_out_on_every_level(r, by)
    points = r.table("eval_summary").query("set == 'checkpoint'").merge(r.brains.rename(columns={"steps": "step"})[["step", "minutes"]], on="step")
    sheet = Sheet("Held-out success as training goes on", 1, 3, (12, 4.4), sharey=True)
    for ax, tier in zip(sheet.axes, TIERS):
        mine = points[points["tier"] == tier].sort_values("step")
        x = mine["step" if by == "step" else "minutes"]
        ax.fill_between(x, mine["low"], mine["high"], color=BLUE, alpha=0.15, lw=0)
        ax.plot(x, mine["rate"], color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1, clip_on=False)
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_formatter(PERCENT)
        x_axis(ax, r, by)
        heading(ax, f"{tier.capitalize()} (difficulty {({'easy': 0, 'medium': 0.5, 'hard': 1})[tier]:g})")
    limit(sheet.axes[2], gate(r.level), f"needed for the next level: {gate(r.level):.0%}")
    sheet.axes[0].set_ylabel("Episodes that reached the goal")
    sheet.finish(r, "eval_success_vs_steps" if by == "step" else "eval_success_wallclock", points, held_out_caption(
        r, f"{points['episodes'].iloc[0]} episodes for each brain and difficulty. Band: 95% Wilson interval. Not smoothed."), w_pad=2.0)


def final_success_on_every_level(r: Results) -> None:
    final = r.everywhere("eval_summary").query("set == 'final'")
    order = [r.level, *(level for level in r.levels if level != r.level)]
    sheet = Sheet("Final brain: success on every level", size=(9.5, 1.9 + 0.48 * len(order)))
    ax = sheet.axes[0]
    for place, level in enumerate(reversed(order)):
        mine = final[final["level"] == level].set_index("tier")
        for lift, tier in zip((0.24, 0.0, -0.24), TIERS):
            if tier in mine.index:
                row, y = mine.loc[tier], place + (lift if len(mine) > 1 else 0.0)
                ax.hlines(y, row["low"], row["high"], color=TIER_COLOURS[tier], lw=2, zorder=3)
                ax.plot(row["rate"], y, "o", ms=8, color=TIER_COLOURS[tier], mec="white", mew=1, zorder=4)
        ax.vlines(gate(level), place - 0.42, place + 0.42, **REFERENCE)
        ax.annotate(f"{mine.loc['hard', 'successes']:.0f} of {mine.loc['hard', 'episodes']:.0f}", (1.015, place), va="center", color=INK, fontsize=9.5, annotation_clip=False)
    ax.set_yticks(range(len(order)), ["The course" if level == COURSE else called(level) for level in reversed(order)])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set(xlim=(0, 1.0), ylim=(-0.55, len(order) - 0.45), xlabel="Episodes that reached the goal. On the right: on the hardest difficulty")
    ax.xaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend([Line2D([], [], color=c, lw=2, marker="o", ms=7, mec="white") for c in TIER_COLOURS.values()], TIERS, frameon=False, fontsize=9, labelcolor=INK_2, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3)
    sheet.finish(r, "success_by_difficulty", final, held_out_caption(r, f"Brain after {final['step'].iloc[0] / 1e6:.2f}M steps, {final['episodes'].iloc[0]} episodes for each dot. Lines: 95% Wilson interval. Dashed: needed. "
                 "The course has only one difficulty."))


def success_by_difficulty(r: Results) -> None:
    if len(r.levels) > 1:
        return final_success_on_every_level(r)
    final = r.table("eval_summary").query("set == 'final'").set_index("tier").loc[list(TIERS)].reset_index()
    sheet = Sheet("Final brain: success by difficulty", size=(6.4, 5.0))
    ax = sheet.axes[0]
    ax.bar(range(3), final["rate"], width=0.42, color=BLUE, zorder=2)
    ax.errorbar(range(3), final["rate"], yerr=[final["rate"] - final["low"], final["high"] - final["rate"]], fmt="none", ecolor=INK, elinewidth=1.4, capsize=5, zorder=4)
    for i, row in final.iterrows():
        ax.annotate(f"{row['rate']:.1%}", (i, row["high"]), xytext=(0, 6), textcoords="offset points", ha="center", color=INK, fontsize=11, weight="bold")
    ax.hlines(gate(r.level), 1.62, 2.38, **REFERENCE)
    ax.annotate(f"needed: {gate(r.level):.0%}", (2.4, gate(r.level)), xytext=(2, 0), textcoords="offset points", va="center", color=INK_2, fontsize=8.5)
    ax.set_xticks(range(3), [f"{t.capitalize()}\n{s} of {n}" for t, s, n in zip(final["tier"], final["successes"], final["episodes"])])
    ax.set(xlim=(-0.5, 2.95), ylim=(0, 1.12), yticks=np.arange(0, 1.01, 0.2), ylabel="Episodes that reached the goal")
    ax.yaxis.set_major_formatter(PERCENT)
    sheet.finish(r, "success_by_difficulty", final, held_out_caption(r, f"Brain after {final['step'].iloc[0] / 1e6:.2f}M steps. Lines on the bars: 95% Wilson interval."))


def spawn_heatmap(r: Results, cells: int = 6) -> None:
    episodes = r.table("eval_final")
    sheet = for_each_tier(r, "Success by start position", 5.0, sharey=True)
    edges_x, edges_z = (np.linspace(np.floor(episodes[c].min()), np.ceil(episodes[c].max()), cells + 1) for c in ("start_x", "start_z"))
    parts = []
    for ax, tier in zip(sheet.axes, r.tiers):
        mine = episodes[episodes["tier"] == tier]
        n = np.histogram2d(mine["start_z"], mine["start_x"], (edges_z, edges_x))[0]
        won = mine[mine["outcome"] == "success"]
        k = np.histogram2d(won["start_z"], won["start_x"], (edges_z, edges_x))[0]
        rate = np.divide(k, n, out=np.full_like(k, np.nan), where=n > 0)
        picture = ax.pcolormesh(edges_x, edges_z, rate, cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolor="white", lw=2)
        for i, j in np.argwhere(n > 0):
            ax.text((edges_x[j] + edges_x[j + 1]) / 2, (edges_z[i] + edges_z[i + 1]) / 2, f"{int(k[i, j])}/{int(n[i, j])}", ha="center", va="center", fontsize=7.5,
                    color="white" if rate[i, j] > 0.45 else INK)
            parts.append({"tier": tier, "x_from": edges_x[j], "x_to": edges_x[j + 1], "z_from": edges_z[i], "z_to": edges_z[i + 1], "episodes": n[i, j], "successes": k[i, j]})
        ax.set(aspect="equal", xlabel="Start x (m)")
        ax.grid(False)
        heading(ax, r.named(tier, f"{len(won)} of {len(mine)}"))
    sheet.axes[0].set_ylabel("Start z (m)")
    sheet.colour_bar(picture, "Success", format=PERCENT)
    data = pd.DataFrame(parts)
    sheet.finish(r, "spawn_heatmap", data, held_out_caption(
        r, "The platform from above. Written in each cell: successes / episodes that started there. With so few episodes a single cell can be off by "
           f"about ±{100 * 1.96 * 0.5 / np.sqrt(data['episodes'].median()):.0f} percentage points."), w_pad=1.5)


def successes(r: Results, at_least: int = 10) -> pd.DataFrame:
    won = r.table("eval_final").query("outcome == 'success'")
    if len(won) < at_least:
        raise NothingToShow(f"only {len(won)} of the final episodes reached the goal")
    return won


def landing_scatter(r: Results) -> None:
    won = successes(r)
    sheet = for_each_tier(r, "Where the car stops, seen from above", 5.2, sharex=True, sharey=True)
    fastest = max(1.0, won["arrival_speed"].quantile(0.98))
    bay = r.level in WITH_A_BAY
    edge = 3.0 if bay else 2.3
    parts, picture = [], None
    for ax, tier in zip(sheet.axes, r.tiers):
        mine = won[won["tier"] == tier]
        dx, dz = mine["final_x"] - mine["goal_x"], mine["final_z"] - mine["goal_z"]
        allowed = {"fill": False, "ec": INK_2, "lw": 1.2, "ls": (0, (5, 4))}
        ax.add_patch(Rectangle((-BAY[0] / 2, -BAY[1] / 2), *BAY, **allowed) if bay else Circle((0, 0), GOAL_RADIUS, **allowed))
        ax.plot(0, 0, marker="+", ms=12, color=INK, mew=1.4, zorder=5)
        picture = ax.scatter(dx, dz, c=mine["arrival_speed"], cmap=MARKS, vmin=0, vmax=fastest, s=20, lw=0.4, edgecolor="white", zorder=3)
        ax.set(aspect="equal", xlim=(-edge, edge), ylim=(-edge, edge), xlabel="Error in x (m)")
        ax.grid(True, axis="both")
        median = np.hypot(dx, dz).median()
        heading(ax, r.named(tier, f"{len(mine)} successes" + (f", median {median:.2f} m off" if len(mine) else "")))
        parts.append(pd.DataFrame({"tier": tier, "error_x": dx, "error_z": dz, "arrival_speed": mine["arrival_speed"]}))
    sheet.axes[0].set_ylabel("Error in z (m)")
    sheet.colour_bar(picture, "Speed on arrival (m/s)")
    sheet.finish(r, "landing_scatter", pd.concat(parts), held_out_caption(
        r, "Only episodes that reached the goal. " + (f"Dots: the middle of the car. Dashed: the lines of the bay; all of the car, {CAR_WIDTH:.2f} m wide, has to stand between them. Colour: speed when the car was {GOAL_RADIUS:g} m away." if bay else
           "Cross: centre of the goal. Dashed circle: the 2 m allowed. Colour: speed when the car entered that circle.")), w_pad=1.5)


def histogram(ax, values: pd.Series, bins, colour: str = BLUE) -> pd.DataFrame:
    counts, edges = np.histogram(values, bins)
    share = counts / max(1, len(values))
    ax.bar(edges[:-1], share, width=np.diff(edges), align="edge", color=colour, edgecolor="white", lw=1.0, zorder=2)
    ax.yaxis.set_major_formatter(PERCENT)
    return pd.DataFrame({"from": edges[:-1], "to": edges[1:], "episodes": counts, "share": share})


def middle(ax, values: pd.Series, unit: str) -> None:
    """Marks the median above the bars."""
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.axvline(values.median(), **{**REFERENCE, "zorder": 3})
    ax.annotate(f"median {values.median():.2g} {unit}", (values.median(), 1), xycoords=("data", "axes fraction"), xytext=(5, -4), textcoords="offset points", va="top",
                color=INK_2, fontsize=8.5)


def time_to_goal(r: Results) -> None:
    won = successes(r)
    sheet = for_each_tier(r, "Time to the goal", 4.2, sharex=True, sharey=True)
    bins = np.linspace(0, np.ceil(won["time"].quantile(0.995)), 31)
    parts = []
    for ax, tier in zip(sheet.axes, r.tiers):
        mine = won.loc[won["tier"] == tier, "time"]
        parts.append(histogram(ax, mine, bins).assign(tier=tier))
        ax.set_xlabel("Seconds")
        heading(ax, r.named(tier, f"{len(mine)} successes"))
    for ax, tier in zip(sheet.axes, r.tiers):
        if (won["tier"] == tier).any():
            middle(ax, won.loc[won["tier"] == tier, "time"], "s")
        ax.set_ylim(0, max(p["share"].max() for p in parts) * 1.2)
    sheet.axes[0].set_ylabel("Share of the successes")
    sheet.finish(r, "time_to_goal", pd.concat(parts), held_out_caption(r, "Only episodes that reached the goal. The time includes the second that the car has to stand still there."), w_pad=2.0)


def landing_quality(r: Results) -> None:
    won = successes(r)
    measures = {"position_error": ("Distance from the goal at the end (m)", "m"), "arrival_speed": ("Speed on entering the goal circle (m/s)", "m/s"),
                "landing_speed": ("Speed into the surface at touch-down (m/s)", "m/s"), "landing_tilt": ("Tilt at touch-down (degrees)", "°")}
    shown = {k: v for k, v in measures.items() if won[k].notna().sum() >= 10}
    sheet = Sheet("How well it stops", 1, len(shown), (4.1 * max(2, len(shown)), 4.2))
    parts = []
    for ax, (name, (label, unit)) in zip(sheet.axes, shown.items()):
        values = won[name].dropna()
        parts.append(histogram(ax, values, np.linspace(0, values.quantile(0.995), 31)).assign(measure=name))
        middle(ax, values, unit)
        ax.set_xlabel(label)
        heading(ax, f"{len(values)} episodes")
    sheet.axes[0].set_ylabel("Share of the successes")
    left_out = [measures[k][0].lower() for k in measures if k not in shown]
    sheet.finish(r, "landing_quality", pd.concat(parts), held_out_caption(
        r, "All three difficulties together, only episodes that reached the goal." if len(r.tiers) > 1 else "Only episodes that reached the goal.", *(["Not shown, because the car hardly ever left the ground: " + " and ".join(left_out) + "."] if left_out else [])),
        w_pad=2.0)


def side_of(corners: list, across: int) -> np.ndarray:
    """The outline of a block from above (across = 0: z against x) or from the side (across = 1: z against height)."""
    points = np.array(corners)[:, [2, across]]
    return points[ConvexHull(points).vertices]


LANES = {"Away from the start: zigzag, ramp, loop": -32.0, "Back again: wall, ceiling": 0.0, "Away again: hole, slot, car park": 32.0}      # and where their middles are, in m


def drives_over_the_course(r: Results, tier: str = "hard") -> None:
    """The recorded drives on the map, and each lane from the side. The map is the one that the app exports."""
    course = json.loads(COURSE_LAYOUT.read_text())
    traces = r.table("eval_traces").query("tier == @tier")
    outcomes = r.table("eval_final").query("tier == @tier").set_index("episode")["outcome"]
    data = traces[["episode", "time", "x", "y", "z"]].assign(outcome=traces["episode"].map(outcomes))
    sheet = Sheet(f"{traces['episode'].nunique()} drives over the course", 3, 2, (15.0, 9.6), width_ratios=(1.12, 1.0))
    grid = sheet.axes[0].get_gridspec()
    for ax in sheet.axes[::2]:
        ax.remove()
    above, sides = sheet.fig.add_subplot(grid[:, 0]), sheet.axes[1::2]
    half_x, half_z = course["HalfSize"]
    above.add_patch(Rectangle((-half_z, -half_x), 2 * half_z, 2 * half_x, fc="#f3f4f6", ec="#c9ced5", lw=1.2, zorder=0))
    turn, (loop, radius, shift) = np.linspace(0, 2 * np.pi, 121), ((-35.0, 19.0), LOOP_RADIUS, LOOP_SHIFT)
    for block in course["Blocks"]:
        surface, corners = block["Surface"], np.array(block["Corners"])
        if surface == "Platform":
            continue
        ceiling = surface == "Ceiling"
        above.add_patch(Polygon(side_of(corners, 0), fc=BLUE if ceiling else INK_2, alpha=0.08 if ceiling else 0.45, lw=0, zorder=1))
        for ax, lane in zip(sides, LANES.values()):
            low, high = corners[:, 0].min(), corners[:, 0].max()
            inside, spans = lane - 16 < (low + high) / 2 < lane + 16, low < lane < high       # a wall with an opening is drawn where the opening is
            if inside and (spans or surface in ("Pillar", "Ramp")):
                ax.add_patch(Polygon(side_of(corners, 1), fc=INK_2, alpha=0.18 if surface == "Pillar" else 0.5, lw=0, zorder=1))
    for vehicle in course["Vehicles"]:
        for box in vehicle["Boxes"][:1]:
            above.add_patch(Polygon(side_of(box, 0), fc=INK_2, alpha=0.3, lw=0, zorder=1))
            sides[2].add_patch(Polygon(side_of(box, 1), fc=INK_2, alpha=0.4, lw=0, zorder=1))
    for edge in (-LOOP_WIDTH / 2, LOOP_WIDTH / 2):
        above.plot(loop[1] + radius * np.sin(turn), loop[0] + shift * turn / (2 * np.pi) + edge, color=INK_2, lw=1.0, alpha=0.6, zorder=2)
    sides[0].plot(loop[1] + radius * np.sin(turn), radius * (1 - np.cos(turn)), color=INK_2, lw=2.5, alpha=0.5, zorder=2)
    for _, path in data.groupby("episode"):
        outcome = path["outcome"].iloc[0]
        look = dict(color=OUTCOME_COLOURS[outcome], lw=0.9, alpha=0.6, zorder=3 if outcome == "success" else 4)
        above.plot(path["z"], path["x"], **look)
        for ax, lane in zip(sides, LANES.values()):
            here = path["x"].between(lane - 16, lane + 16)
            ax.plot(path["z"].where(here), path["y"].where(here), **look)
        if outcome != "success":
            above.plot(path["z"].iloc[-1], path["x"].iloc[-1], "X", ms=8, color=OUTCOME_COLOURS[outcome], mec="white", mew=0.8, zorder=6)
    above.set(aspect="equal", xlim=(-half_z - 1, half_z + 1), ylim=(half_x + 1, -half_x - 1), xlabel="z (m)", ylabel="x (m)")
    above.grid(False)
    heading(above, "From above")
    for ax, name in zip(sides, LANES):
        ax.set(xlim=(-half_z, half_z), ylim=(0, 17), ylabel="Height (m)")
        heading(ax, name)
    sides[1].invert_xaxis()         # so that the cars always go from left to right
    sides[2].set_xlabel("z (m)")
    counts = data.groupby("episode")["outcome"].first().value_counts()
    above.legend([Line2D([], [], color=OUTCOME_COLOURS[o], lw=2) for o in counts.index], [f"{OUTCOME_NAMES[o]} ({n})" for o, n in counts.items()], frameon=False, fontsize=9, labelcolor=INK_2, loc="lower right",
                 bbox_to_anchor=(1.0, 0.995), ncols=5, columnspacing=1.2, handlelength=1.4)
    sheet.finish(r, "trajectories", data.drop(columns="outcome").merge(outcomes.rename("outcome"), left_on="episode", right_index=True), held_out_caption(
        r, f"The first {traces['episode'].nunique()} episodes of the test. A cross marks where a drive that failed came to its end. On the right each of the three lanes from the side, always from left to right; walls are drawn where their opening is."), w_pad=2.0, h_pad=1.5)


PLACES = ["Car park" if part == "Parked" else part for part in COURSE_PARTS]


def teaching(r: Results) -> None:
    """A brain that was taught by others: what it could do after each exam."""
    marks = r.everywhere("teaching")
    table = marks.pivot(index="level", columns="round", values="rate").loc[list(dict.fromkeys(marks["level"]))]
    sheet = Sheet("What one brain has learnt from the brains of all the levels", size=(1.25 * len(table.columns) + 3.6, 0.42 * len(table) + 2.4))
    ax = sheet.axes[0]
    picture = ax.pcolormesh(table.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolor="white", lw=2)
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        ax.text(j + 0.5, i + 0.5, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.45 else INK, fontsize=10)
    situations = marks.groupby("round")["situations"].first()
    ax.set_xticks(np.arange(len(table.columns)) + 0.5, [f"{n}\n{situations[n] / 1e6:.1f}M" for n in table.columns])
    ax.set_yticks(np.arange(len(table)) + 0.5, table.index)
    ax.invert_yaxis()
    ax.grid(False)
    ax.set(xlabel="Rounds of teaching, and situations it has been told about", ylabel="Tested on level")
    sheet.colour_bar(picture, "Held-out success", format=PERCENT)
    sheet.finish(r, "teaching", marks, held_out_caption(r, f"{marks['episodes'].iloc[0]} episodes for each cell on the hardest difficulty, so a cell can be off by up to ±10 percentage points. In every round it drives on all levels, "
                 "and the brain that has passed a level says what it would do there."))


def past_each_part(drives: pd.DataFrame) -> pd.DataFrame:
    """For every drive on the course: has it got past each of the obstacles?"""
    return pd.DataFrame({part: drives["stage"] > goal for part, goal in COURSE_PARTS.items()}, index=drives.index)


def how_far(r: Results) -> None:
    """On the course: how many of the held-out drives get past each obstacle, for every brain of the run."""
    drives = r.table("eval_checkpoints")
    shares = past_each_part(drives).groupby(drives["step"]).mean()
    sheet = Sheet("How far the cars get on the course", size=(10.5, 4.9))
    sheet.colour_bar(by_age(sheet.axes[0], shares.T.set_axis(PLACES)), "Got past it", format=PERCENT)
    data = shares.rename_axis("step").reset_index().melt("step", var_name="obstacle", value_name="share")
    sheet.finish(r, "how_far", data, held_out_caption(r, f"{drives.groupby('step').size().iloc[0]} drives from the start line for each brain, one brain to a column. The first obstacle is at the bottom. "
                 "Whoever got past one has got past all those below it. Not smoothed."))


def where_it_ends(r: Results) -> None:
    """On the course: the obstacle at which each of the final test drives came to its end, and how."""
    drives = r.table("eval_final")
    lost = drives[drives["outcome"] != "success"]
    at = pd.Series(np.searchsorted(list(COURSE_PARTS.values()), lost["stage"]), index=lost.index)       # the obstacle that the next goal belongs to
    table = pd.crosstab(at, lost["outcome"]).reindex(index=range(len(COURSE_PARTS)), columns=[o for o in OUTCOME_COLOURS if o != "success"], fill_value=0)
    came = np.array([len(drives), *past_each_part(drives).sum().to_numpy()[:-1]])
    sheet = Sheet("Where the final brain still fails", size=(9.5, 4.9))
    ax, left = sheet.axes[0], np.zeros(len(table))
    for outcome in table:
        ax.barh(range(len(table)), table[outcome], left=left, height=0.5, color=OUTCOME_COLOURS[outcome], edgecolor="white", lw=1.0, zorder=2, label=OUTCOME_NAMES[outcome])
        left += table[outcome].to_numpy()
    for i, (total, arrived) in enumerate(zip(left, came)):
        ax.annotate(f"{total:.0f} of the {arrived} that got here" + (f" ({total / arrived:.1%})" if arrived else ""), (total, i), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9.5)
    ax.set_yticks(range(len(table)), PLACES)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set(xlim=(0, max(5.0, left.max()) * 1.55), xlabel="Drives that ended there")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=4)
    data = table.assign(obstacle=list(COURSE_PARTS), arrived=came)
    sheet.finish(r, "where_it_ends", data, held_out_caption(r, f"{len(drives)} drives from the start line, {len(drives) - len(lost)} of them parked in the bay. The obstacles in the order in which they come."))


def between_the_pillars(r: Results) -> None:
    """On the course: the way of many cars through the zigzag from above, and that of those that hit a pillar."""
    course = json.loads(COURSE_LAYOUT.read_text())
    data = r.table("eval_zigzag")
    drives = [(hit, path[["x", "z"]].to_numpy()) for (_, _, hit), path in data.groupby(["env_seed", "episode", "hit"])]
    sheet = Sheet(f"{len(drives):,} drives through the zigzag", size=(7.6, 8.8))
    ax = sheet.axes[0]
    for block in course["Blocks"]:
        if block["Surface"] == "Pillar":
            low, high = np.min(block["Corners"], axis=0), np.max(block["Corners"], axis=0)
            ax.add_patch(Rectangle((low[0], low[2]), high[0] - low[0], high[2] - low[2], fc=INK_2, lw=0, alpha=0.75, zorder=2))
    handles = []
    for hit, colour, look, name in ((0, BLUE, dict(lw=0.6, alpha=0.18, zorder=3, rasterized=True), "got through"), (1, ORANGE, dict(lw=1.7, zorder=5), "hit a pillar")):
        paths = [path for h, path in drives if h == hit]
        ax.add_collection(LineCollection(paths, colors=colour, **look))
        handles.append((Line2D([], [], color=colour, lw=2), f"{name} ({len(paths):,})"))
        if hit and paths:
            ax.plot(*np.array([path[-1] for path in paths]).T, "X", ms=8, color=colour, mec="white", mew=0.8, zorder=6)
    ax.set(aspect="equal", xlim=(-course["HalfSize"][0], -16), ylim=(data["z"].min() - 0.7, data["z"].max() + 0.7), xlabel="x (m)", ylabel="z (m)")
    ax.grid(False)
    ax.legend(*zip(*handles), frameon=False, fontsize=9.5, labelcolor=INK_2, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    sheet.finish(r, "between_the_pillars", data, held_out_caption(r, "Seen from above: the cars start at the bottom and drive upwards, each line is the middle of one car. Grey: the pillars. A cross marks the middle of a car that has hit one."))


def trajectories(r: Results, tier: str = "hard") -> None:
    if r.level == COURSE:
        return drives_over_the_course(r, tier)
    traces = r.table("eval_traces").query("tier == @tier")
    episodes = r.table("eval_final").query("tier == @tier").set_index("episode")
    straight = r.level == "Drive"      # nothing in the way: turn every path so that its goal lies straight ahead
    names = {"success": "reached the goal", "crash": "crashed", "fall": "fell off", "other": "ran out of time or on its roof"}
    colours = {"success": BLUE, "crash": ORANGE, "fall": AQUA, "other": INK_2}
    parts = []
    for number, path in traces.groupby("episode"):
        e = episodes.loc[number]
        along, across = path["z"], path["x"]
        if straight:
            angle = np.arctan2(e["goal_z"] - e["start_z"], e["goal_x"] - e["start_x"])
            x, z = path["x"] - e["goal_x"], path["z"] - e["goal_z"]
            along, across = x * np.cos(angle) + z * np.sin(angle), z * np.cos(angle) - x * np.sin(angle)
        parts.append(pd.DataFrame({"episode": number, "outcome": e["outcome"], "time": path["time"], "along": along, "across": across, "height": path["y"]}))
    data = pd.concat(parts)

    # The panel from above has the same scale both ways. Its height follows from the paths, so that all of them fit in;
    # where that would be too high, the panel shows more of the length instead.
    ring = [-GOAL_RADIUS, GOAL_RADIUS] if straight else []
    (left, right), (low, high) = ((min(data[c].min(), *ring), max(data[c].max(), *ring)) if ring else (data[c].min(), data[c].max()) for c in ("along", "across"))
    length, breadth = right - left, high - low
    above = float(np.clip(9.6 * breadth / length + 0.5, 2.0, 9.0))
    shown, middle = 1.06 * max(length, 9.6 * breadth / (above - 0.5)), (left + right) / 2
    sheet = Sheet({"Drive": "Fifty drives to the goal", "Zigzag": "Fifty drives through the pillars", "Loop": "Fifty drives round the loop"}.get(r.level, "Fifty flights"), 2, 1, (10, above + 4.2), height_ratios=(above, 2.1), sharex=True)
    top, side = sheet.axes
    for part in parts:
        outcome = part["outcome"].iloc[0]
        colour = colours.get(outcome, INK_2)
        for ax, y in ((top, "across"), (side, "height")):
            ax.plot(part["along"], part[y], color=colour, lw=1.1, alpha=0.65, zorder=3 if outcome == "success" else 4)
        top.plot(part["along"].iloc[0], part["across"].iloc[0], "o", ms=4, color=colour, mec="white", mew=0.6, zorder=5)
    if straight:
        top.add_patch(Circle((0, 0), GOAL_RADIUS, fill=False, ec=INK, lw=1.4, zorder=6))
        top.annotate("goal", (0, GOAL_RADIUS), xytext=(0, 5), textcoords="offset points", ha="center", color=INK_2, fontsize=9)
    top.set(aspect="equal", adjustable="datalim", ylabel="Sideways (m)", xlim=(middle - shown / 2, middle + shown / 2))
    side.set(xlabel="Distance to the goal along the straight line (m)" if straight else "Along the platform, z (m)", ylabel="Height (m)")
    hole = opening(r.level, episodes["difficulty"].iloc[0])
    side.set_ylim(0, max(3.0, traces["y"].max() * 1.15, hole.middle + hole.height / 2 + 1.4 if hole else 0.0))
    if r.level == "Ceiling":
        side.plot([-CEILING_HALF_LENGTH, CEILING_HALF_LENGTH], [CEILING, CEILING], color=INK_2, lw=3, alpha=0.55, solid_capstyle="butt", zorder=5)
        side.annotate(f"ceiling, {CEILING:g} m", (CEILING_HALF_LENGTH, CEILING), xytext=(0, 4), textcoords="offset points", ha="right", color=INK_2, fontsize=9)
    height = wall(r.level, episodes["difficulty"].iloc[0])
    if height:
        for ax in (top, side):
            ax.axvspan(-0.5, 0.5, ymax=height / side.get_ylim()[1] if ax is side else 1, color=INK_2, alpha=0.55, lw=0, zorder=5)
        side.annotate(f"wall, {height:g} m", (0.5, height / 2), xytext=(6, 0), textcoords="offset points", va="center", color=INK_2, fontsize=9, zorder=6)
    if hole:
        grey = dict(color=INK_2, alpha=0.55, lw=0, zorder=5)
        for sign in (-1, 1):
            top.add_patch(Rectangle((-0.5, sign * hole.width / 2 if sign > 0 else -hole.half), 1, hole.half - hole.width / 2, **grey))
        side.add_patch(Rectangle((-0.5, 0), 1, hole.middle - hole.height / 2, **grey))
        side.add_patch(Rectangle((-0.5, hole.middle + hole.height / 2), 1, hole.wall - hole.middle - hole.height / 2, **grey))
        side.annotate(f"{hole.name}, {hole.width:.1f} m wide and {hole.height:.1f} m high", (0.5, hole.middle + hole.height / 2), xytext=(6, 3), textcoords="offset points", color=INK_2, fontsize=9, zorder=6)
    if r.level == "Zigzag":
        for x, z in pillars(episodes["difficulty"].iloc[0]):
            top.add_patch(Rectangle((z - PILLAR_WIDTH / 2, x - PILLAR_WIDTH / 2), PILLAR_WIDTH, PILLAR_WIDTH, color=INK_2, alpha=0.7, lw=0, zorder=2))
        for z in PILLAR_ROWS:
            side.add_patch(Rectangle((z - PILLAR_WIDTH / 2, 0), PILLAR_WIDTH, PILLAR_HEIGHT, color=INK_2, alpha=0.3, lw=0, zorder=2))
        side.annotate(f"pillars, {PILLAR_HEIGHT:g} m high", (PILLAR_ROWS[-1] + PILLAR_WIDTH / 2, 0), xytext=(6, 26), textcoords="offset points", color=INK_2, fontsize=9)
    if r.level == "Loop":
        turn, tilt = np.linspace(0, 2 * np.pi, 121), np.radians(5.0 + 7.0 * episodes["difficulty"].iloc[0])
        along, across = LOOP_AT[1] + LOOP_RADIUS * np.sin(turn), LOOP_AT[0] + LOOP_SHIFT * turn / (2 * np.pi)
        for edge in (-LOOP_WIDTH / 2, LOOP_WIDTH / 2):
            top.plot(along, across + edge, color=INK_2, lw=1.2, alpha=0.6, zorder=2)
        side.plot(along, LOOP_RADIUS * (1 - np.cos(turn)), color=INK_2, lw=2.5, alpha=0.5, zorder=2)
        end = RAMP_FOOT + RAMP_LENGTH * np.cos(tilt)
        top.add_patch(Rectangle((RAMP_FOOT, LOOP_AT[0] - RAMP_WIDTH / 2), end - RAMP_FOOT, RAMP_WIDTH, color=INK_2, alpha=0.25, lw=0, zorder=2))
        side.fill([RAMP_FOOT, end, end], [0, RAMP_LENGTH * np.sin(tilt), 0], color=INK_2, alpha=0.5, lw=0, zorder=2)
        side.annotate(f"loop, {2 * LOOP_RADIUS:g} m high", (LOOP_AT[1] + LOOP_RADIUS, LOOP_RADIUS), xytext=(8, 0), textcoords="offset points", va="center", color=INK_2, fontsize=9)
    if r.level == "CarPark":
        width, long, tall = PARKED_CAR
        for x, z in parked_cars(episodes["difficulty"].iloc[0]):
            top.add_patch(Rectangle((z - long / 2, x - width / 2), long, width, color=INK_2, alpha=0.4, lw=0, zorder=2))
        for z in PARKED_ROWS:
            side.add_patch(Rectangle((z - long / 2, 0), long, tall, color=INK_2, alpha=0.4, lw=0, zorder=2))
        top.add_patch(Rectangle((PARKED_ROWS[FREE_ROW] - BAY[1] / 2, (FREE_BAY - BAYS / 2) * BAY[0]), BAY[1], BAY[0], fill=False, ec=INK, lw=1.2, zorder=6))
        side.annotate("parked cars", (PARKED_ROWS[-1] + long / 2, tall), xytext=(0, 4), textcoords="offset points", ha="right", color=INK_2, fontsize=9)
    heading(top, "From above")
    heading(side, "From the side")
    counts = episodes.loc[traces["episode"].unique(), "outcome"].map(lambda o: o if o in names else "other").value_counts()
    top.legend([Line2D([], [], color=colours[o], lw=2) for o in counts.index], [f"{names[o]} ({n})" for o, n in counts.items()], frameon=False, fontsize=9, labelcolor=INK_2, loc="lower left",
               bbox_to_anchor=(0.18, 1.0), ncols=4)
    sheet.finish(r, "trajectories", data, held_out_caption(
        r, f"The first {traces['episode'].nunique()} episodes of the {tier} test, difficulty {episodes['difficulty'].iloc[0]:g}. Dots: where they start.",
        "Every path is turned so that its goal lies at 0 and straight ahead." if straight else ""), h_pad=1.5)
    (left, right), (low, high) = top.get_xlim(), top.get_ylim()
    if not (data["along"].between(left, right).all() and data["across"].between(low, high).all()):
        raise ValueError("the view from above cuts off some of the paths")


ACTUATORS = {"throttle": "Throttle", "steer": "Steering", "front_left": "Front left rocket", "front_right": "Front right rocket", "rear_left": "Rear left rocket",
             "rear_right": "Rear right rocket", "main": "Main rocket", "yaw": "Yaw thruster"}


def behaviour_trace(r: Results, tier: str = "hard") -> None:
    traces = r.table("eval_traces").query("tier == @tier")
    episodes = r.table("eval_final").query("tier == @tier").set_index("episode").loc[traces["episode"].unique()]
    won = episodes[episodes["outcome"] == "success"].sort_values("time")
    chosen = (won if len(won) else episodes.sort_values("time")).index[(len(won) or len(episodes)) // 2]
    path, e = traces[traces["episode"] == chosen], episodes.loc[chosen]
    sheet = Sheet(f"One episode in detail: it {OUTCOME_NAMES[e['outcome']]} after {e['time']:.1f} s", 4, 1, (10, 8.6), sharex=True, height_ratios=(1, 1, 1, 2.1))
    height, speed, attitude, actuators = sheet.axes
    t = path["time"]
    height.plot(t, path["y"], color=BLUE, lw=2)
    height.set_ylim(0, max(2.0, path["y"].max() * 1.2))
    heading(height, "Height of the car's centre (m)")
    speed.plot(t, path["speed"], color=BLUE, lw=2)
    speed.set_ylim(0, None)
    heading(speed, "Speed (m/s)")
    path = path.assign(roll=np.unwrap(path["roll"], period=360))      # a car that rolls goes on past 180 degrees and does not start again at -180
    for name, colour in (("roll", BLUE), ("pitch", ORANGE)):
        attitude.plot(t, path[name], color=colour, lw=2, label=name)
    attitude.set_ylim(min(-20, path[["roll", "pitch"]].min().min() * 1.2), max(20, path[["roll", "pitch"]].max().max() * 1.2))
    if path["roll"].abs().max() > 150:
        attitude.yaxis.set_major_locator(MultipleLocator(180))      # degrees: half a turn
    attitude.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="lower right", bbox_to_anchor=(1, 0.95), ncols=2)
    heading(attitude, "Roll and pitch (degrees)")
    rows = path[list(ACTUATORS)].to_numpy().T
    edges = np.append(t.to_numpy(), t.iloc[-1] + DECISION)
    picture = actuators.pcolormesh(edges, np.arange(9), rows, cmap=DIVERGING, vmin=-1, vmax=1, rasterized=True)
    actuators.hlines(np.arange(1, 8), edges[0], edges[-1], color="white", lw=2.5)
    actuators.set_yticks(np.arange(8) + 0.5, list(ACTUATORS.values()))
    actuators.invert_yaxis()
    actuators.grid(False)
    actuators.set_xlabel("Time (s)")
    actuators.set_xlim(0, edges[-1])
    heading(actuators, "Commands (rockets 0 to 1, the others −1 to 1)")
    sheet.colour_bar(picture, "Command")
    sheet.finish(r, "behaviour_trace", path, held_out_caption(
        r, f"Episode {chosen} of the {r.test}: " + ("of the successful ones among the first 50, the one with the median time." if len(won) else "no traced episode succeeded, so this is the one with the median length.")),
        h_pad=1.2)


def parts_of_the_way(r: Results, starts: pd.DataFrame) -> pd.Series:
    """For every practice start on a level with a flight: which part of the way it leaves to be done."""
    rolled = starts["start_rolled"].fillna(0.0) if "start_rolled" in starts else pd.Series(0.0, starts.index)
    up, z = starts["start_y"] - starts["start_y"].min(), starts["start_z"]
    near = np.hypot(starts["goal_x"] - starts["start_x"], starts["goal_z"] - z) < 4.0
    if r.level == "Zigzag":
        stage = starts["start_stage"]
        names = ["Before the first row", "Past one row", "Past two rows", "Past three rows", "Past all four rows", "Near the goal"]
        choice = [stage == 0, stage == 1, stage == 2, stage == 3, ~near]
    elif r.level == "Loop":
        stage = starts["start_stage"]       # 1 after the ramp, and one more after every eighth of the loop but the last
        names = ["In front of the loop", "On its first quarter", "On its second quarter", "On its third quarter", "On its last quarter", "Behind the loop", "Near the goal"]
        round_ = (starts["start_x"] - LOOP_AT[0]) / LOOP_SHIFT       # the way sideways grows steadily with the way round
        choice = [(stage == 1) & (starts["start_z"] <= LOOP_AT[1]), stage < 3, stage < 5, stage < 7, (stage == 7) | (up > 0.3) & ~near & round_.between(0.6, 1.2), ~near]
    elif r.level == "Ceiling":
        names = ["Climbing", "Rolling over on the way up", "On the ceiling, before the marker", "On the ceiling, at the marker", "Rolling back, falling", "Upright again, coming down", "Near the goal"]
        before = starts["start_stage"] == 0
        choice = [before & (rolled == 0), before & (rolled < 179.9), before, rolled.between(179.9, 180.1), rolled.between(180.1, 359.9), rolled > 359.9]
    elif r.level == "Hole":
        names = ["Climbing up to the hole", "Lined up in front of it", "In the hole", "Coming down behind the wall", "Near the goal"]
        choice = [z < -5, z < -2.5, z < 3, ~near]
    elif r.level == "Slot":
        names = ["On the run at the wall", "Lying down", "In the slot", "Getting up behind it", "Coming down", "Near the goal"]
        choice = [z < -7.5, z < -2.75, z < 2.75, ~near & (z < 7.0), ~near]
    elif r.level == "CarPark":
        names = ["Climbing", "Above the row in front of it", "Coming down to the bay", "Between the parked cars"]
        choice = [starts["goal_distance"] > 9.5, starts["goal_distance"] > 4.5, up > 1.5]
    elif r.level == "Traffic":
        names = ["Climbing behind the truck", "Above it, before its middle", "Above it, past its middle", "Coming down in front of it", "Near the goal"]
        high, before = starts["start_y"] > 4.4, starts["start_stage"] == 0      # m; the truck is 3.5 m high
        choice = [before & ~high, before, high & ~near, ~near]
    elif rolled.max() == 0.0:
        names = ["Climbing, before the wall", "Above the wall", "Coming down behind it", "Near the goal"]
        choice = [z < -3, z < 3, ~near & (up > 0.04)]
    else:
        names = ["Climbing, before the roll", "In the first half of the roll", "In the second half of the roll", "Behind the wall, roll done"]
        choice = [rolled == 0, rolled < 180, rolled < 359.9]
    return pd.Series(pd.Categorical(np.select(choice, names[:-1], names[-1]), categories=names, ordered=True), index=starts.index)


def by_age(ax, table: pd.DataFrame, most: float | None = None):
    """One column for each saved brain, by its steps, and one row for each part of the way, the first at the bottom. Shares from 0 to 1, or anything from -most to most."""
    steps = table.columns.to_numpy()
    middle = (steps[1:] + steps[:-1]) / 2
    edges = np.concatenate([[steps[0] - (middle[0] - steps[0])], middle, [steps[-1] + (steps[-1] - middle[-1])]])
    picture = ax.pcolormesh(edges, np.arange(len(table) + 1), table.to_numpy(dtype=float), edgecolor="white", lw=1.5, **({"cmap": DIVERGING.reversed(), "vmin": -most, "vmax": most} if most else {"cmap": SEQUENTIAL, "vmin": 0, "vmax": 1}))
    ax.set_yticks(np.arange(len(table)) + 0.5, table.index)
    ax.xaxis.set_major_formatter(FuncFormatter(millions))
    ax.set_xticks([s for s in ax.get_xticks() if 0 <= s <= steps[-1]])
    ax.set_xlabel("Environment steps")
    ax.grid(False)
    return picture


def worth_of_the_way(r: Results) -> None:
    """On the course: what every critic of the run expects to earn from each part of the way on. The driver goes where the critic expects more."""
    data = r.table("critic")
    table = data.pivot(index="obstacle", columns="step", values="worth").loc[list(COURSE_PARTS)].set_axis(PLACES)
    sheet = Sheet("What the critic expects from here on", size=(9.5, 4.9))
    sheet.colour_bar(by_age(sheet.axes[0], table, table.abs().max().max()), "Expected reward")
    sheet.axes[0].set_ylabel("Next obstacle")
    sheet.finish(r, "worth_of_the_way", data, f"Run {r.run.id}, 1 seed. Each column is the critic saved with one brain. All of them judge the same {data.groupby('step')['situations'].sum().iloc[0]:,} moments of good drives, {data['situations'].min()} or more for "
                 f"each row. Rewards count less the later they come: what comes 30 s later counts {r.gamma ** (30 / DECISION):.0%}. The first obstacle is at the bottom. Not smoothed.")


def from_the_end(table: pd.DataFrame) -> bool:
    """Was the end of the way learnt first and its beginning last? The rows are the parts of the way, the beginning first; what counts is the first brain
    that manages a part in half of the drives. A part that no brain manages counts as last."""
    first = [next((step for step, rate in row.items() if rate >= 0.5), np.inf) for _, row in table.iterrows()]
    return all(later <= earlier for earlier, later in zip(first, first[1:]))


def obstacle_by_obstacle(r: Results) -> None:
    """On the course: how good every brain is at each single obstacle, and how often it makes it to the end from there."""
    drives = r.table("eval_practice")
    ends = np.array(list(COURSE_PARTS.values()))
    before = np.searchsorted(ends, drives["start_stage"])           # the obstacle that was the next one at the start
    drives = drives.assign(obstacle=pd.Categorical.from_codes(before, list(COURSE_PARTS)), past=drives["stage"] > ends[before], parks=drives["outcome"] == "success")
    data = drives.groupby(["obstacle", "step"], observed=False)[["past", "parks"]].agg(["mean", "size"])
    data = pd.DataFrame({"past": data["past", "mean"], "parks": data["parks", "mean"], "episodes": data["past", "size"]}).reset_index()
    sheet = Sheet("One obstacle at a time", 1, 2, (13.0, 4.9))
    for ax, what, text in zip(sheet.axes, ("past", "parks"), ("Gets past this obstacle, starting right before it", "Parks at the end of the course from there")):
        picture = by_age(ax, data.pivot(index="obstacle", columns="step", values=what).set_axis(PLACES))
        heading(ax, text)
    sheet.axes[1].set_yticklabels([])
    sheet.colour_bar(picture, "Share of the drives", format=PERCENT)
    sheet.finish(r, "learnt_backwards", data, f"Run {r.run.id}, 1 seed. Each column is one saved brain, without randomness, on {drives.groupby('step').size().iloc[0]} practice starts, shared by the rows: "
                 "moments of recorded drives over the course. The first obstacle is at the bottom. Not smoothed; a single cell can be off by 10 percentage points.", w_pad=1.5)


def learnt_backwards(r: Results) -> None:
    """Success from starts along the flight, for every brain of the run: which part was learnt first?"""
    if r.level == COURSE:
        return obstacle_by_obstacle(r)
    practice = r.table("eval_practice").query("tier == 'easy'")
    usual = r.table("eval_checkpoints").query("tier == 'easy'")
    practice = practice.assign(part=parts_of_the_way(r, practice), won=practice["outcome"] == "success")
    rates = practice.groupby(["part", "step"], observed=True)["won"].agg(["mean", "size"]).reset_index()
    whole = usual.assign(part="On the ground, the usual start", won=usual["outcome"] == "success").groupby(["part", "step"])["won"].agg(["mean", "size"]).reset_index()
    data = pd.concat([whole, rates]).rename(columns={"mean": "success", "size": "episodes"})
    order = [whole["part"].iloc[0], *practice["part"].cat.categories]
    table = data.pivot(index="part", columns="step", values="success").reindex(index=order, columns=np.sort(data["step"].unique()))
    where = {"Zigzag": "through the pillars", "Loop": "round the loop", "Ceiling": "to the ceiling and back", "Hole": "through the hole", "Slot": "through the slot", "CarPark": "into the free bay", "Traffic": "over the truck"}.get(r.level, "over the wall")
    sheet = Sheet(f"The way {where} is learnt backwards" if from_the_end(table) else f"From where each brain finds the way {where}", size=(9.5, 1.6 + 0.45 * len(table)))
    sheet.colour_bar(by_age(sheet.axes[0], table), "Success from there", format=PERCENT)
    sheet.finish(r, "learnt_backwards", data, f"Run {r.run.id}, 1 seed. Each column is one saved brain on the easiest difficulty, without randomness. Top: starts that leave only the end of the way to do. "
                 f"Bottom row: {usual.groupby('step').size().iloc[0]} held-out episodes for each brain. Other rows: {practice.groupby('step').size().iloc[0]} practice starts for each brain, shared by the rows. "
                 "Not smoothed; a single cell can be off by 10 percentage points.")


TURNED = (15, 30, 45, 60, 75, 90, 105, 120, 150, 180, 360)      # degrees that a car has already turned over at a practice start


def fronts(r: Results) -> pd.DataFrame:
    """For every age of the brain and every part of the roll: how often the cars try to finish it, and how often they do and park."""
    drives = r.table("eval_tries").query("start_rolled < 359.9")            # with the roll done there is nothing left to try
    names = ["climbing, not begun", *(f"{a or 1} to {b}°" for a, b in zip((0, *TURNED[:-1]), TURNED))]
    drives = drives.assign(turned=pd.cut(drives["start_rolled"], [-1, 0.5, *TURNED], labels=names), parks=drives["outcome"] == "success",
                           tries=(drives["outcome"] != "timeout") | (drives["rolled"] >= 335))      # who flies on upright and lands is out of time in the end
    groups = drives.groupby(["step", "turned"], observed=False)
    return groups[["tries", "parks"]].mean().assign(episodes=groups.size()).reset_index()


def draw_fronts(axes, data: pd.DataFrame):
    for ax, what, text in zip(axes, ("tries", "parks"), ("Tries to finish the roll", "Finishes the roll and parks")):
        picture = by_age(ax, data.pivot(index="turned", columns="step", values=what))
        heading(ax, text)
    axes[1].set_yticklabels([])
    return picture


FRONTS_EXPLAINED = "Lowest wall, with the randomness of training. Rows: how far a car has already turned over at a practice start. A car that does not try flies on upright."


def roll_fronts(r: Results) -> None:
    """On the level Roll: where the cars manage the roll, and where they do not even try."""
    data = fronts(r)
    sheet = Sheet("Trying the roll, and managing it", 1, 2, (12, 4.8))
    sheet.colour_bar(draw_fronts(sheet.axes, data), "Share of the drives", format=PERCENT)
    sheet.finish(r, "roll_fronts", data, f"Run {r.run.id}, 1 seed. {FRONTS_EXPLAINED} {data['episodes'].min()} to {data['episodes'].max()} drives for each cell. Not smoothed.")


def passages(r: Results, tier: str) -> pd.DataFrame:
    """Where and how the traced cars cross the plane of the wall for the first time, in between two decisions."""
    outcomes = r.table("eval_final").query("tier == @tier").set_index("episode")["outcome"]
    rows = []
    for number, path in r.table("eval_traces").query("tier == @tier").groupby("episode"):
        z = path["z"].to_numpy()
        crossed = np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0))
        if len(crossed):
            a, b = path.iloc[crossed[0]], path.iloc[crossed[0] + 1]
            share = -a["z"] / (b["z"] - a["z"])
            turn = (b["roll"] - a["roll"] + 180) % 360 - 180
            rows.append({"episode": number, "outcome": outcomes[number], "x": a["x"] + share * (b["x"] - a["x"]), "y": a["y"] + share * (b["y"] - a["y"]),
                         "roll": a["roll"] + share * turn, "speed": a["speed"] + share * (b["speed"] - a["speed"])})
    return pd.DataFrame(rows, columns=["episode", "outcome", "x", "y", "roll", "speed"])


def outline(x: float, y: float, roll: float) -> np.ndarray:
    """The four corners of the body as seen from behind. Positive roll lifts the right side."""
    width, height, up = BODY
    corners = np.array([[-width / 2, up - height / 2], [width / 2, up - height / 2], [width / 2, up + height / 2], [-width / 2, up + height / 2]])
    a = np.radians(roll)
    return corners @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, y)


def through_the_hole(r: Results, tier: str = "hard") -> None:
    """Seen from behind: how much room do the cars leave at the edges of the hole?"""
    difficulty = r.table("eval_final").query("tier == @tier")["difficulty"].iloc[0]
    hole = opening(r.level, difficulty)
    data, flights = passages(r, tier), r.table("eval_traces").query("tier == @tier")["episode"].nunique()
    if hole is None or data.empty:
        raise NothingToShow("no car got through the wall")
    margin = 1.0
    breadth, height = hole.width + 2 * margin, hole.height + 2 * margin
    sheet = Sheet(f"Through the {hole.name}, seen from behind", size=(8.0, 2.0 + 6.6 * height / breadth))
    ax = sheet.axes[0]
    ax.set_facecolor("#a3a7ac")
    ax.add_patch(Rectangle((-hole.width / 2, hole.middle - hole.height / 2), hole.width, hole.height, color="white", lw=0, zorder=1))
    for car in data.sort_values("outcome", ascending=False).itertuples():
        ax.add_patch(Polygon(outline(car.x, car.y, car.roll), closed=True, fill=False, ec=OUTCOME_COLOURS[car.outcome], lw=1.1, alpha=0.7, zorder=3))
    ax.set(xlim=(-breadth / 2, breadth / 2), ylim=(hole.middle - height / 2, hole.middle + height / 2), aspect="equal", xlabel="Sideways (m)", ylabel="Height (m)")
    ax.grid(False)
    counts = data["outcome"].value_counts()
    ax.legend([Line2D([], [], color=OUTCOME_COLOURS[o], lw=2) for o in counts.index], [f"{OUTCOME_NAMES[o]} ({n})" for o, n in counts.items()], frameon=False, fontsize=9, labelcolor=INK_2,
              loc="lower left", bbox_to_anchor=(0, 1.0), ncols=4)
    sheet.finish(r, "through_the_hole", data, held_out_caption(
        r, "Outlines of the cars at the moment their middle is in the wall, "
        + (f"in the first {flights} episodes of the {tier} test. " if len(data) == flights else f"in {len(data)} of the first {flights} episodes of the {tier} test: the others never got that far. ") +
        f"The {hole.name} is {hole.width:.1f} m wide and {hole.height:.1f} m high, a car {BODY[0]} m and {BODY[1]} m."))


def over_the_truck(r: Results, tier: str = "hard") -> None:
    """The traffic from the side, as seen by somebody who rides on the truck: how do the cars get over it?"""
    episodes = r.table("eval_final").query("tier == @tier").set_index("episode")
    parts = []
    for number, path in r.table("eval_traces").query("tier == @tier").groupby("episode"):
        e = episodes.loc[number]
        parts.append(pd.DataFrame({"episode": number, "outcome": e["outcome"], "time": path["time"], "ahead": path["z"] - TRUCK.at(e["traffic_time"] + path["time"]), "across": path["x"] - TRUCK.lane, "height": path["y"]}))
    data = pd.concat(parts)
    left, right = -24.0, 50.0
    sheet = Sheet("Over the truck, seen from the truck", size=(11, 4.4))
    ax = sheet.axes[0]
    for part in parts:
        ax.plot(part["ahead"], part["height"], color=OUTCOME_COLOURS[part["outcome"].iloc[0]], lw=1.1, alpha=0.6, zorder=3)
    ax.add_patch(Rectangle((TRUCK.tail, 0.4), TRUCK.cab - TRUCK.tail, TRUCK.roof - 0.4, color="#a3a7ac", lw=0, zorder=2))
    ax.add_patch(Rectangle((TRUCK.cab, 0.4), TRUCK.nose - TRUCK.cab, TRUCK.cab_roof - 0.4, color="#a3a7ac", lw=0, zorder=2))
    ax.plot([0, 0], [TRUCK.roof, TRUCK.roof + TRUCK.band], color=INK, lw=2, zorder=4)
    ax.annotate(f"passing here counts: up to {TRUCK.band:g} m above the roof", (0, TRUCK.roof + TRUCK.band), xytext=(4, 2), textcoords="offset points", va="bottom", color=INK_2, fontsize=9)
    ax.set(xlim=(left, right), ylim=(0, max(9.5, 1.1 * data.loc[data["ahead"].between(left, right), "height"].max())), xlabel="Ahead of the middle of the truck (m)", ylabel="Height (m)")
    counts = episodes.loc[data["episode"].unique(), "outcome"].value_counts()
    ax.legend([Line2D([], [], color=OUTCOME_COLOURS[o], lw=2) for o in counts.index], [f"{OUTCOME_NAMES[o]} ({n})" for o, n in counts.items()], frameon=False, fontsize=9, labelcolor=INK_2,
              loc="lower left", bbox_to_anchor=(0, 1.0), ncols=4)
    sheet.finish(r, "over_the_truck", data, held_out_caption(
        r, f"Paths of the car's middle in the first {data['episode'].nunique()} episodes of the {tier} test, measured from the truck, which drives on at {TRUCK.speed:g} m/s. So a car that has parked moves to the left here."))


TRAINING = (reward_curve, loss_curves, ppo_health, schedules, outcomes_stacked, reward_components, value_calibration, curriculum, throughput, dashboard)
EVALUATION = (eval_success_vs_steps, success_by_difficulty, spawn_heatmap, landing_scatter, time_to_goal, landing_quality, trajectories, behaviour_trace)
HOLE = (through_the_hole,)          # on levels with a hole in the wall
ROAD = (over_the_truck,)            # on the level Traffic
SEVERAL = (how_far, where_it_ends)  # on the course
CRITIC = (worth_of_the_way,)        # after make critic, on the course
ZIGZAG = (between_the_pillars,)     # after make eval ARGS='--only zigzag', on the course
TAUGHT = (teaching,)                # of a run of rocketcar.teach, the only one
PRACTICE = (learnt_backwards,)      # after make eval ARGS='--only practice', on levels with a wall
TRIES = (roll_fronts,)              # after make eval ARGS='--only tries', on the level Roll
CLOCK = (reward_curve, eval_success_vs_steps)      # also drawn against training time


def draw(job: tuple[str, str, str]) -> tuple[str, str]:
    """Returns the name, and why the graph is missing if it is."""
    run_id, name, by = job
    try:
        globals()[name](Results(run_id), **({"by": by} if by != "step" else {}))
        return name, ""
    except NothingToShow as reason:
        return name, str(reason)


def possible(run_id: str, only: list[str] | None = None) -> list[tuple[str, str, str]]:
    """Every graph the run has data for, as draw() takes them."""
    evaluated, practised, tried, taught, judged, weaving = ((Run(run_id).data / f"{name}.csv").exists() for name in ("eval_final", "eval_practice", "eval_tries", "teaching", "critic", "eval_zigzag"))
    if taught:
        return [(run_id, f.__name__, "step") for f in TAUGHT if not only or f.__name__ in only]
    level = Results(run_id).level
    special = (HOLE if opening(level, 1.0) else ROAD if level == "Traffic" else SEVERAL if level == COURSE else ()) if evaluated else ()
    chosen = [f for f in TRAINING + ((obstacles_in_training,) if level == COURSE else ()) + (EVALUATION if evaluated else ()) + special + (PRACTICE if practised else ()) + (TRIES if tried else ()) + (CRITIC if judged and level == COURSE else ()) + (ZIGZAG if weaving else ()) if not only or f.__name__ in only]
    return [(run_id, f.__name__, "step") for f in chosen] + [(run_id, f.__name__, "minutes") for f in chosen if f in CLOCK]


def draw_all(run_id: str, only: list[str] | None = None) -> list[tuple[str, str]]:
    """Draws them. Returns those that had nothing to show, with the reason."""
    with ProcessPoolExecutor(6) as pool:
        return [(name, reason) for name, reason in pool.map(draw, possible(run_id, only)) if reason]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--only", nargs="*", help="names of graphs")
    args = parser.parse_args()
    for name, reason in draw_all(args.run, args.only):
        print(f"no {name}: {reason}")
    print(f"Graphs are in {Run(args.run).plots}")
    if not any((Run(args.run).data / f"{name}.csv").exists() for name in ("eval_final", "teaching")):
        print(f"The graphs on held-out starts need a test first: make eval RUN={args.run}")


if __name__ == "__main__":
    main()
