"""Graphs that compare whole runs. They are saved in artifacts/project/plots.

    python -m rocketcar.plots_project                       # every graph in the list RUNS below
    python -m rocketcar.plots_project seed_comparison       # one of them
    python -m rocketcar.plots_project seed_comparison Drive_s1 Drive_s2                             # or with other runs
    python -m rocketcar.plots_project transfer_benefit "from Drive's brain=Wall_s2" "from scratch=Wall_s2_scratch"
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .data import called
from .gallery import titled
from .paths import Run, whose
from .plots import FRONTS_EXPLAINED, PERCENT, Results, Sheet, draw_fronts, fronts, gate, heading, limit, millions
from .style import AQUA, BLUE, INK, INK_2, ORANGE, REFERENCE, SEQUENTIAL
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from scipy.stats import fisher_exact

COLOURS = (BLUE, ORANGE, AQUA)      # at most three lines share a panel

# What each graph compares: run ids, or label=run id. The retention matrix is measured first, with make retention.
RUNS = {
    "level_comparison": ("Drive_s1", "Zigzag_s1", "Wall_s1", "Roll_s1", "Loop_s1", "Ceiling_s1", "Hole_s1", "Slot_s1", "CarPark_s1", "Traffic_s1", "Course_s1"),
    "learning_curves": ("Drive_s1", "Drive_s2", "Drive_s3", "Zigzag_s1", "Loop_s1", "Wall_s1", "Roll_s1", "Ceiling_s1", "Hole_s1", "Slot_s1", "CarPark_s1", "Traffic_s1", "Course_s1"),
    "one_brain_for_all": ("Drive_s1", "Zigzag_s1", "Loop_s1", "Wall_s1", "Roll_s1", "Ceiling_s1", "Hole_s1", "Slot_s1", "CarPark_s1", "Traffic_s1", "Course_s1"),
    "retention_matrix": ("Drive=Drive_s1", "Zigzag=Zigzag_s1", "Wall=Wall_s1", "Roll=Roll_s1", "Loop=Loop_s1", "Ceiling=Ceiling_s1", "Hole=Hole_s1", "Slot=Slot_s1", "Car park=CarPark_s1", "Traffic=Traffic_s1", "Wall from scratch=Wall_s1_scratch",
                         "All levels, taught=Taught_s1", "Course=Course_s1"),
    "transfer_benefit": ("from Drive's brain=Wall_s1", "from scratch=Wall_s1_scratch"),
    "seed_comparison": ("Drive_s1", "Drive_s2", "Drive_s3"),
    "ablation_reward": ("Drive_s1_10min_rocketsoff", "Drive_s1_10min_approach", "Drive_s1_10min_signed4", "Drive_s1_10min_approach4"),
    "ablation_controls": ("0 = half power=Drive_s1_10min_crash", "0 = off=Drive_s1_10min_rocketsoff"),
    "ablation_centre": ("any place in the ring=Drive_s1_10min_rocketsoff", "more for the middle=Drive_s1_10min_centre"),
    "ablation_failure": ("Cannot see its roll=Roll_s1_crash", "Can see it=Roll_s1"),
    "ablation_roll_seen": ("Cannot see whether it has rolled=Roll_s1_crash", "Can see it=Roll_s1"),
}


ENOUGH = {"level_comparison": 2, "learning_curves": 2, "seed_comparison": 2}      # so many of their runs are enough for these; the others need all of theirs


def tested(graph: str) -> list[str]:
    """Those of its runs that have been tested. None, if they are too few for the graph."""
    named = [text for text in RUNS[graph] if (Run(text.rpartition("=")[2]).data / "eval_summary.csv").exists()]
    return named if len(named) >= ENOUGH.get(graph, len(RUNS[graph])) else []


def possible() -> list[str]:
    """The graphs for which there are results."""
    return [graph for graph in RUNS if ((Project.run.data / "retention.csv").exists() if graph == "retention_matrix" else tested(graph))]


class Project:
    """Stands in for a run: the folder these graphs go to."""
    run = Run("project")


def seeds(runs: list[Results]) -> str:
    n = len({r.meta.get("seed") for r in runs})
    return f"{n} seed{'s' if n > 1 else ''}"


def held_out(r: Results, tier: str = "hard") -> pd.DataFrame:
    points = r.table("eval_summary").query("set == 'checkpoint' and tier == @tier").sort_values("step")
    return points.assign(run=r.run.id)


def success_axis(ax, last: float, level: str) -> None:
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, last)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.xaxis.set_major_formatter(FuncFormatter(millions))
    ax.set_xlabel("Environment steps")
    ax.axhline(gate(level), **REFERENCE)
    ax.annotate(f"needed: {gate(level):.0%}", (0, gate(level)), xycoords=("axes fraction", "data"), xytext=(4, -4), textcoords="offset points", va="top", color=INK_2, fontsize=8.5)


def level_comparison(runs: dict[str, Results]) -> None:
    rows = []
    for r in runs.values():
        final = r.table("eval_summary").query("set == 'final' and tier == 'hard'").iloc[0]
        rows.append({"level": r.level, "run": r.run.id, "rate": final["rate"], "low": final["low"], "high": final["high"], "successes": final["successes"],
                     "episodes": final["episodes"], "minutes": r.meta["minutes"], "steps": r.meta["final_step"], "needed": gate(r.level)})
    data = pd.DataFrame(rows)
    sheet = Sheet("The levels compared", 2, 1, (max(8.0, 0.8 * len(data) + 1.6), 6.6))
    success, time = sheet.axes
    x = np.arange(len(data))
    success.bar(x, data["rate"], width=0.4, color=BLUE, zorder=2)
    success.errorbar(x, data["rate"], yerr=[data["rate"] - data["low"], data["high"] - data["rate"]], fmt="none", ecolor=INK, elinewidth=1.4, capsize=4, zorder=4)
    success.hlines(data["needed"], x - 0.36, x + 0.36, **REFERENCE)
    success.set_ylim(0, 1.05)
    success.yaxis.set_major_formatter(PERCENT)
    heading(success, "Held-out success on the hardest difficulty")
    time.bar(x, data["minutes"], width=0.4, color=BLUE, zorder=2)
    heading(time, "Training time (minutes)")
    names = data["level"].map(called)
    success.set_xticks(x, [f"{l}\n{s} of {n}" for l, s, n in zip(names, data["successes"], data["episodes"])], fontsize=8.5)
    time.set_xticks(x, names)
    for ax in sheet.axes:
        ax.set_xlim(-0.6, len(data) - 0.4)      # so that each level has its two bars one above the other
    sheet.finish(Project, "level_comparison", data, f"Runs {', '.join(data['run'])}, 1 seed each. Lines on the bars: 95% Wilson interval. Dashed: needed to pass the level. "
                 "Training time counts the level's own run, not those it was built on.", h_pad=2.0)


def learning_curves(runs: dict[str, Results]) -> None:
    """How good the brains on the way were. One panel for each level; several runs on the same level are its seeds."""
    levels: dict[str, list[Results]] = {}
    for r in runs.values():
        levels.setdefault(r.level, []).append(r)
    rows = -(-(len(levels) + 1) // 4)       # one place is for the legend
    sheet = Sheet("Held-out success on every level as training goes on", rows, 4, (10.4, 1.0 + 2.25 * rows), sharey=True)
    parts = []
    for ax, (level, same) in zip(sheet.axes, levels.items()):
        curves = [held_out(r) for r in same]
        for points in curves:
            ax.fill_between(points["step"], points["low"], points["high"], color=BLUE, alpha=0.15 if len(same) == 1 else 0.08, lw=0)
            ax.plot(points["step"], points["rate"], color=BLUE, lw=1.8 if len(same) == 1 else 1.1, marker="o", ms=3.4, mec="white", mew=0.5, clip_on=False, zorder=3)
        ax.axhline(gate(level), **REFERENCE)
        ax.set(xlim=(0, max(points["step"].max() for points in curves)), ylim=(0, 1.0))
        ax.yaxis.set_major_formatter(PERCENT)
        ax.xaxis.set_major_formatter(FuncFormatter(millions))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelleft=True)
        passed = [points.loc[points["rate"] >= gate(level), "step"].min() for points in curves]
        if np.isfinite(passed).all():
            first, last = (f"{f(passed) / 1e6:.1f}" for f in (min, max))
            ax.annotate(f"{gate(level):.0%} after\n{first if first == last else f'{first} to {last}'}M steps", (0.98, 0.06), xycoords="axes fraction", ha="right", color=INK, fontsize=9, linespacing=1.35)
        heading(ax, titled(level) + (f", {len(same)} seeds" if len(same) > 1 else ""))
        parts += [points[["run", "step", "rate", "low", "high", "episodes"]].assign(level=level) for points in curves]
    for ax in sheet.axes[len(levels):]:
        ax.set_axis_off()
    sheet.axes[len(levels)].legend([Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=4), Patch(color=BLUE, alpha=0.15, lw=0), Line2D([], [], **REFERENCE)],
                                   ["one brain on the way", "95% interval", "needed to pass"], frameon=False, fontsize=9.5, labelcolor=INK_2, loc="upper left", borderaxespad=0.0)
    data = pd.concat(parts)
    sheet.finish(Project, "learning_curves", data, f"Runs {', '.join(runs_named(list(runs.values())))}, 1 seed each unless the panel says otherwise. Every dot: {data['episodes'].iloc[0]} drives from held-out starts on the hardest "
                 "difficulty, without randomness. Band: 95% Wilson interval. Not smoothed. Across: environment steps, on a scale of its own for every level. In the corner: the steps of the first tested brain that was good enough.", h_pad=1.4)


def one_brain_for_all(runs: dict[str, Results]) -> None:
    """The brains that know one level each, and the one that can do everything, in the same final test."""
    numbers, last = ["successes", "episodes", "rate", "low", "high"], "set == 'final' and tier == 'hard'"
    everyone = next(r for r in runs.values() if len(r.levels) > 1)
    its = everyone.everywhere("eval_summary").query(last).set_index("level")[numbers]
    rows = []
    for r in runs.values():
        one = {"level": r.level, "brain": "the one for all", "run": everyone.run.id, **its.loc[r.level]}
        if r is not everyone:
            own = {"level": r.level, "brain": "of this level", "run": r.run.id, **r.table("eval_summary").query(last).iloc[0][numbers]}
            one["p"] = fisher_exact([[b["successes"], b["episodes"] - b["successes"]] for b in (own, one)])[1]
            rows.append(own)
        rows.append(one)
    data = pd.DataFrame(rows).astype({"successes": int, "episodes": int})
    order = list(dict.fromkeys(data["level"]))[::-1]
    begin = min(0.8, np.floor(20 * data["low"].min()) / 20)
    sheet = Sheet(f"One brain for everything, beside {len(order) - 1} that know one level each", size=(9.5, 1.95 + 0.46 * len(order)))
    ax = sheet.axes[0]
    looks = {"of this level": (ORANGE, 0.17, 1.075), "the one for all": (BLUE, -0.17, 1.15)}
    for b in data.itertuples():
        colour, lift, column = looks[b.brain]
        y = order.index(b.level) + (lift if (data["level"] == b.level).sum() > 1 else 0.0)
        ax.hlines(y, b.low, b.high, color=colour, lw=2, zorder=3)
        ax.plot(b.rate, y, "o", ms=8, color=colour, mec="white", mew=1, zorder=4, clip_on=False)
        for text, x in ((f"{b.successes}", column), *([(f"{b.p:.1g}" if b.p < 0.001 else f"{b.p:.2g}" if b.p < 0.095 else f"{b.p:.1f}", 1.24)] if b.p == b.p else [])):
            ax.annotate(text, (x, order.index(b.level)), xycoords=("axes fraction", "data"), ha="right", va="center", color=INK, fontsize=9.5, annotation_clip=False)
    for text, x in (("own", 1.075), ("one", 1.15), ("p", 1.24)):
        ax.annotate(text, (x, 1.0), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="right", va="bottom", color=INK_2, fontsize=9)
    for place, level in enumerate(order):
        ax.vlines(gate(level), place - 0.42, place + 0.42, **REFERENCE)
    ax.set_yticks(range(len(order)), [titled(level) for level in order])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set(xlim=(begin, 1.0), ylim=(-0.6, len(order) - 0.4), xlabel="Held-out success on the hardest difficulty")
    ax.xaxis.set_major_locator(MultipleLocator(0.05 if begin >= 0.5 else 0.2))
    ax.xaxis.set_major_formatter(PERCENT)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.legend([Line2D([], [], color=colour, lw=2, marker="o", ms=7, mec="white") for colour, *_ in looks.values()], ["the level's own brain", "the one brain for all of them"], frameon=False, fontsize=9.5, labelcolor=INK_2,
              loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2)
    sheet.finish(Project, "one_brain_for_all", data, f"Runs {', '.join(dict.fromkeys(data['run']))}, 1 seed each. On the right: how many of {data['episodes'].iloc[0]} held-out drives parked, and p, the chance of a difference at least "
                 f"this large if both were equally good (Fisher's exact test, two-sided). Lines: 95% Wilson interval. The axis begins at {begin:.0%}. Dashed: needed to pass, 80%, on Drive 90%.")


def origins(brains: dict[str, str]) -> str:
    """Which brain each of these started from, as in "Wall's from Drive's". Those that began with a new one are left out."""
    return ", ".join(f"{whose(brain)} from {whose(parent)}" for brain, run in brains.items() if (parent := Run(run).starts_from)) or "all began with a new one"


def teaching(brains: dict[str, str]) -> str:
    """A sentence about a brain that did not find out for itself."""
    taught = [brain for brain, run in brains.items() if "teachers" in json.loads(Run(run).meta.read_text())]
    return "".join(f' "{brain}" was shown by the brains of the single levels what they would do.' for brain in taught)


def retention_matrix(_) -> None:
    """Rows: whose brain. Columns: on which level."""
    path = Project.run.data / "retention.csv"
    data = pd.read_csv(path)
    order = list(dict.fromkeys(data["brain"]))
    columns = list(dict.fromkeys(data["tested_on"]))
    table = data.pivot(index="brain", columns="tested_on", values="rate").loc[order, columns]
    sheet = Sheet("What each brain can still do", size=(0.78 * len(columns) + 2.9, 0.52 * len(order) + 2.3))
    ax = sheet.axes[0]
    picture = ax.pcolormesh(table.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolor="white", lw=2)
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        if np.isfinite(v):
            ax.text(j + 0.5, i + 0.5, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.45 else INK, fontsize=10)
    ax.set_xticks(np.arange(len(columns)) + 0.5, map(called, columns))
    ax.set_yticks(np.arange(len(order)) + 0.5, order)
    ax.invert_yaxis()
    ax.grid(False)
    ax.set(xlabel="Tested on level", ylabel="Brain trained on")
    sheet.colour_bar(picture, "Held-out success", format=PERCENT)
    sheet.finish(Project, "retention_matrix", data, f"Runs {', '.join(dict.fromkeys(data['run']))}. {data['episodes'].iloc[0]} held-out episodes for each cell on the hardest difficulty, "
                 f"so a cell can be off by up to ±10 percentage points. A brain can only have forgotten what the brain it started from could do: {origins(dict(zip(data['brain'], data['run'])))}."
                 + teaching(dict(zip(data['brain'], data['run']))))


def seed_comparison(runs: dict[str, Results]) -> None:
    all_runs = list(runs.values())
    curves = [held_out(r) for r in all_runs]
    last = min(c["step"].max() for c in curves)       # an average is only fair where every seed has been measured
    grid = np.unique(np.concatenate([c["step"][c["step"] <= last] for c in curves]))      # every point that was measured, so the band follows the lines
    lines = np.array([np.interp(grid, c["step"], c["rate"]) for c in curves])
    sheet = Sheet(f"{called(all_runs[0].level)} with {len(all_runs)} seeds")
    ax = sheet.axes[0]
    ax.fill_between(grid, lines.min(axis=0), lines.max(axis=0), color=BLUE, alpha=0.15, lw=0)
    for c in curves:
        ax.plot(c["step"], c["rate"], color=BLUE, lw=0.9, alpha=0.5, clip_on=False)
    ax.plot(grid, lines.mean(axis=0), color=BLUE, lw=2.4, clip_on=False)
    success_axis(ax, max(c["step"].max() for c in curves), all_runs[0].level)
    ax.set_ylabel("Held-out success, hardest difficulty")
    data = pd.concat([*curves, pd.DataFrame({"run": "mean", "step": grid, "rate": lines.mean(axis=0), "low": lines.min(axis=0), "high": lines.max(axis=0)})])
    sheet.finish(Project, "seed_comparison", data, f"Runs {', '.join(runs_named(all_runs))}, {seeds(all_runs)}. Thick: mean. Band: lowest to highest seed. Faint: each seed. "
                 f"{curves[0]['episodes'].iloc[0]} episodes for each brain. Not smoothed.")


def runs_named(runs: list[Results]) -> list[str]:
    return [r.run.id for r in runs]


def draw_held_out(ax, runs: dict[str, Results], last: float) -> list[pd.DataFrame]:
    """Held-out success of a few runs, by steps."""
    parts = []
    for (label, r), colour in zip(runs.items(), COLOURS, strict=False):
        points = held_out(r)
        ax.fill_between(points["step"], points["low"], points["high"], color=colour, alpha=0.12, lw=0)
        ax.plot(points["step"], points["rate"], color=colour, lw=2, marker="o", ms=5, mec="white", mew=0.8, label=label, clip_on=False, zorder=3)
        parts.append(points[["step", "rate", "low", "high", "episodes"]].assign(what="held-out success", label=label, run=r.run.id))
    success_axis(ax, last, next(iter(runs.values())).level)
    heading(ax, "Held-out success on the hardest difficulty")
    return parts


def draw_rewards(ax, runs: dict[str, Results], last: float) -> list[pd.DataFrame]:
    """Reward per episode of a few runs, by steps."""
    parts = []
    for (label, r), colour in zip(runs.items(), COLOURS, strict=False):
        stat = r.t.reward_name
        raw, smooth = r.t.get(stat), r.t.smooth(stat, r.window)
        ax.plot(raw.index, raw, color=colour, lw=0.8, alpha=0.3)
        ax.plot(smooth.index, smooth, color=colour, lw=2, label=label)
        parts.append(pd.DataFrame({"what": "reward", "label": label, "run": r.run.id, "step": raw.index, "raw": raw.values, "smoothed": smooth.values}))
    ax.set_xlim(0, last)
    ax.xaxis.set_major_formatter(FuncFormatter(millions))
    ax.set_xlabel("Environment steps")
    heading(ax, "Reward per episode in training")
    ax.legend(frameon=False, labelcolor=INK_2, loc="lower right")
    return parts


def side_by_side(rows: list[dict[str, Results]], name: str, title: str, caption: str, decorate=lambda reward, success, runs: None) -> None:
    """Reward and held-out success of a few runs, next to each other. One row for each group of runs."""
    sheet = Sheet(title, len(rows), 2, (12, 1.0 + 4.0 * len(rows)))
    parts, everything = [], [r for runs in rows for r in runs.values()]
    last = max(r.t.mean.index[-1] for r in everything)
    for runs, reward, success in zip(rows, sheet.axes[::2], sheet.axes[1::2]):
        parts += draw_rewards(reward, runs, last) + draw_held_out(success, runs, last)
        decorate(reward, success, runs)
    sheet.finish(Project, name, pd.concat(parts), f"Runs {', '.join(runs_named(everything))}, {seeds(everything)}. {caption} "
                 f"Reward: thick line averaged over {everything[0].window} summaries, faint line not smoothed. Success: 95% Wilson interval as a band, not smoothed.", w_pad=2.5, h_pad=2.5)


def ablation_reward(runs: dict[str, Results]) -> None:
    """Signed progress against approach only: a row for every weight, the runs' own settings say where each belongs."""
    def weights(r: Results) -> tuple[float, bool]:
        w = r.meta["reward_weights"]
        return max(w["progress"], w.get("approach", 0.0)), w.get("approach", 0.0) > 0

    def decorate(reward, success, row: dict[str, Results]) -> None:
        weight, _ = weights(next(iter(row.values())))
        heading(reward, f"Reward per episode in training, up to {weight:g} for the way to the goal")
        most = 1 + weight + max(r.meta["reward_weights"].get("centre", 0.0) for r in row.values())
        cheated = max(r.t.get(r.t.reward_name).max() for r in row.values()) > most
        limit(reward, most, "the most that parking can earn", side="right" if cheated else "left", above=cheated)      # where no curve runs

    rows: dict[float, dict[str, Results]] = {}
    for r in sorted(runs.values(), key=weights):
        weight, cheatable = weights(r)
        rows.setdefault(weight, {})["approach only: driving away is free" if cheatable else "signed progress: driving away costs"] = r
    side_by_side(list(rows.values()), "ablation_reward", "A reward that can be cheated",
                 "In each row the two runs earn the same for every metre closer to the goal. One gives it back when it drives away, the other keeps it, so driving back and forth over the goal earns reward without ever parking.", decorate)


def transfer_benefit(runs: dict[str, Results]) -> None:
    side_by_side([runs], "transfer_benefit", "Does the previous level help?", "Same level, same settings; only the brain they start from differs.")


def ablation_controls(runs: dict[str, Results]) -> None:
    side_by_side([runs], "ablation_controls", "What should a rocket do when the brain has no opinion?",
                 "Same rewards, seed, starts and settings. They differ only in what a rocket does at a command of 0, which is about what a new brain says: fire at half power, or stay off.")


def ablation_centre(runs: dict[str, Results]) -> None:
    """Where the cars of the final brains come to rest, and held-out success on the way there."""
    sheet = Sheet("What paying for the middle of the ring does", 1, 2, (12, 5.0))
    where, success = sheet.axes
    bins, parts = np.linspace(0, 3, 31), []
    for (label, r), colour in zip(runs.items(), COLOURS, strict=False):
        end = r.table("eval_final").query("tier == 'hard'")
        off = np.hypot(end["final_x"] - end["goal_x"], end["final_z"] - end["goal_z"])
        share = np.histogram(off, bins)[0] / len(off)
        where.stairs(share, bins, color=colour, alpha=0.15, fill=True)
        where.stairs(share, bins, color=colour, lw=2, label=label)
        parts.append(pd.DataFrame({"what": "distance from the middle", "label": label, "run": r.run.id, "from_m": bins[:-1], "to_m": bins[1:], "share": share, "episodes": len(off)}))
    where.axvline(2.0, **REFERENCE)
    where.annotate("edge of the ring", (2.0, 1.0), xycoords=("data", "axes fraction"), xytext=(5, -4), textcoords="offset points", va="top", color=INK_2, fontsize=8.5)
    where.set_xlim(0, 3)
    where.set_ylim(0)
    where.yaxis.set_major_formatter(PERCENT)
    where.set_xlabel("Distance from the middle at the end (m)")
    heading(where, "Where the final brain's cars come to rest")
    where.legend(frameon=False, labelcolor=INK_2, loc="upper left", bbox_to_anchor=(0.3, 1.0))      # between the bars and the edge of the ring
    parts += draw_held_out(success, runs, max(r.t.mean.index[-1] for r in runs.values()))
    sheet.finish(Project, "ablation_centre", pd.concat(parts), f"Runs {', '.join(runs_named(list(runs.values())))}, {seeds(list(runs.values()))}. The only difference: one of them earns up to 0.3 more for parking near the "
                 f"middle. Left: {parts[0]['episodes'].iloc[0]} held-out starts on the hardest difficulty for each, 10 cm to a step. Right: 95% Wilson interval as a band, not smoothed.", w_pad=2.5)


def ablation_failure(runs: dict[str, Results]) -> None:
    """On the level Roll: where cars try the roll and where they manage it, for runs that do not see whether they have rolled and one that does. One row for each run."""
    tables = {label: fronts(r) for label, r in runs.items()}
    last = max(t["step"].max() for t in tables.values())
    sheet = Sheet("The roll is learnt backwards, once the car can see how far it is", len(runs), 2, (12, 1.0 + 3.7 * len(runs)), sharex=True)
    for i, ((label, table), r) in enumerate(zip(tables.items(), runs.values())):
        axes = sheet.axes[2 * i:2 * i + 2]
        picture = draw_fronts(axes, table)
        for ax in axes:
            heading(ax, f"{label}. {ax.get_title(loc='left')}")
            ax.set_xlim(None, last * 1.02)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.set_xlabel("Environment steps" if i == len(runs) - 1 else "")
    sheet.colour_bar(picture, "Share of the drives", format=PERCENT)
    data = pd.concat([t.assign(label=label, run=runs[label].run.id) for label, t in tables.items()])
    sheet.finish(Project, "ablation_failure", data, f"Runs {', '.join(runs_named(list(runs.values())))}, {seeds(list(runs.values()))}. "
                 f"White: the run had been stopped by then. {FRONTS_EXPLAINED} "
                 f"{data['episodes'].min()} to {data['episodes'].max()} drives for each cell. Not smoothed.", h_pad=2.0)


def ablation_roll_seen(runs: dict[str, Results]) -> None:
    """On the level Roll: what the critic says about cars behind the wall, and what they went on to earn. One panel for each run."""
    tables = {label: r.table("critic") for label, r in runs.items()}
    everything = pd.concat([t.assign(label=label, run=runs[label].run.id) for label, t in tables.items()])
    ends = [everything[["critic", "worth"]].min().min() - 0.1, everything[["critic", "worth"]].max().max() + 0.1]
    sheet = Sheet("Can the critic tell a car that has rolled from one that has not?", 1, len(runs), (5.2 * len(runs) + 0.6, 6.7), sharey=True)
    for ax, (label, table) in zip(sheet.axes, tables.items()):
        ax.plot(ends, ends, **REFERENCE)
        ax.annotate("the critic is right", (ends[0], ends[0]), xytext=(12, 18), textcoords="offset points", rotation=45, rotation_mode="anchor", color=INK_2, fontsize=8.5)
        for (car, colour) in (("has not rolled", ORANGE), ("has rolled", BLUE)):
            cars = table.query("car == @car")
            ax.scatter(cars["critic"], cars["worth"], s=13, color=colour, alpha=0.35, lw=0, zorder=3)
            ax.scatter(cars["critic"].mean(), cars["worth"].mean(), s=120, color=colour, edgecolor="white", lw=1.6, zorder=5, label=f"{car} (large dot: their average)")
        ax.set_xlim(ends)
        ax.set_ylim(ends)
        ax.set_aspect("equal")
        ax.grid(True, axis="both")
        ax.set_xlabel("What the critic expects them to earn")
        heading(ax, label)
    sheet.axes[0].set_ylabel("What they went on to earn")
    sheet.axes[0].legend(frameon=False, labelcolor=INK_2, loc="upper left")
    numbers = [f"{len(t)} cars, critic after {t['step'].iloc[0] / 1e6:.1f}M steps" for t in tables.values()]
    sheet.finish(Project, "ablation_roll_seen", everything, f"Runs {', '.join(runs_named(list(runs.values())))}, {seeds(list(runs.values()))}. Each small dot is one car that was upright in the air 3 to 9 m behind the wall. "
                 "The brain steers it towards what the critic expects more of. Only a car that has rolled can still succeed. "
                 f"Left: {numbers[0]}. Right: {numbers[-1]}.", w_pad=2.0)


GRAPHS = {f.__name__: f for f in (level_comparison, learning_curves, one_brain_for_all, retention_matrix, seed_comparison, ablation_reward, transfer_benefit, ablation_controls, ablation_centre, ablation_failure, ablation_roll_seen)}


def draw(graph: str, named: list[str]) -> str:
    runs = {}
    for text in named:
        label, _, run_id = text.rpartition("=")
        runs[label or run_id] = Results(run_id)
    GRAPHS[graph](runs)
    return str(paths.ARTIFACTS / "project" / "plots" / f"{graph}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("graph", nargs="?", choices=GRAPHS)
    parser.add_argument("runs", nargs="*", help="run ids, or label=run id")
    args = parser.parse_args()
    wanted = [args.graph] if args.graph else possible()
    if left_out := [graph for graph in RUNS if not args.graph and graph not in wanted]:
        print(f"No results yet for {', '.join(left_out)}. RUNS in {Path(__file__).name} says which runs they compare.")
    with ProcessPoolExecutor(4) as pool:
        for picture in pool.map(draw, wanted, [args.runs or tested(graph) for graph in wanted]):
            print(picture)


if __name__ == "__main__":
    main()
