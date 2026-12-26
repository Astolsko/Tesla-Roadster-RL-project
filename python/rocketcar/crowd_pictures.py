"""Sixty cars heading for one goal with brains from untrained to final: the same starts at the same moments, side by side.

    python -m rocketcar.crowd_pictures Drive_s1

The app renders them without opening a window, in half a minute. The starts are held out: training never uses them.
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.image as image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import paths
from .data import COURSE
from .paths import Run, whose
from .showcase import chosen_from
from .style import INK, INK_2, save

SEED = 2_000_000_900
COLUMNS = 4
MOMENTS, ON_THE_COURSE = (2.5, 14.0), (15.0, 65.0)       # seconds after the start: on the way, and settled


def alone(run: Run, brain: dict, folder: Path) -> Path:
    """A folder in which the app finds this brain and no other."""
    folder.mkdir()
    shutil.copy(run.models / brain["file"], folder)
    (folder / "brains.json").write_text(run.listing([brain]))
    return folder


def pictures(run: Run, saved: pd.DataFrame, level: str, folder: Path) -> pd.DataFrame:
    """One picture for each brain and moment, a few at a time. Returns where they are and how many cars had made it."""
    run.check_fit()
    rows, waiting = [], []
    for moment in moments(level):
        for brain in saved.to_dict("records"):
            name = f"{brain['steps']}_{moment:g}"
            command = [paths.binary(), "-batchmode", "--level", level, "--crowd", "1", "--brains", alone(run, brain, folder / name), "--env-seed", SEED, "--panels", "0", "--waves", "1", "--after", moment,
                       "--screenshot", folder / f"{name}.png", "-logFile", folder / f"{name}.log"]
            waiting.append(subprocess.Popen(list(map(str, command)), stdout=subprocess.DEVNULL))
            rows.append({"steps": brain["steps"], "minutes": brain["minutes"], "age": age(brain["minutes"], run.starts_from), "seconds_after_start": moment, "picture": folder / f"{name}.png"})
        for process in waiting:
            process.wait(timeout=180)
        waiting.clear()
    for row in rows:
        log = row["picture"].with_suffix(".log").read_text(errors="replace")
        found = re.search(r"CROWD reached=(\d+) failed=(\d+) cars=(\d+) wave=(\d+)", log)
        if not found or found[4] != "1" or not row["picture"].exists():
            raise RuntimeError(f"no picture of the first wave; the end of the app's log:\n{log[-1500:]}")
        row.update(zip(("reached", "failed", "cars", "wave"), map(int, found.groups())))
    return pd.DataFrame(rows)


def moments(level: str) -> tuple[float, ...]:
    return ON_THE_COURSE if level == COURSE else MOMENTS


def age(minutes: float, starts_from: str | None = None) -> str:
    if minutes == 0:
        return f"{whose(starts_from)[0].upper()}{whose(starts_from)[1:]} brain, before training" if starts_from else "Untrained"
    return f"After {minutes:.0f} minute{'s' * (round(minutes) != 1)}" if minutes >= 1 else f"After {60 * minutes:.0f} seconds"


def draw(run_id: str) -> Path:
    run = Run(run_id)
    level = json.loads(run.meta.read_text())["level"]
    chosen = chosen_from(run)
    chosen = chosen.iloc[np.unique(np.linspace(0, len(chosen) - 1, COLUMNS).round().astype(int))]
    with tempfile.TemporaryDirectory() as folder:
        table = pictures(run, chosen, level, Path(folder))
        fig, axes = plt.subplots(len(moments(level)), len(chosen), figsize=(4 * len(chosen), 6.2), squeeze=False)
        for row, moment in enumerate(moments(level)):
            for ax, (_, shot) in zip(axes[row], table[table["seconds_after_start"] == moment].iterrows()):
                ax.imshow(image.imread(shot["picture"]), interpolation="antialiased")
                ax.set_axis_off()
                if row == 0:
                    ax.set_title(shot["age"], loc="left", color=INK, weight="bold", fontsize=12)
                on_the_way = shot["cars"] - shot["reached"] - shot["failed"]
                parts = [f"{shot['reached']} of {shot['cars']} parked"] + [f"{n} {what}" for n, what in ((shot["failed"], "failed"), (on_the_way, "still trying")) if n]
                ax.text(0, -0.035, f"{moment:g} s after the start: " + ", ".join(parts), transform=ax.transAxes, va="top", color=INK_2, fontsize=9)
        fig.text(0.006, 0.985, "Sixty cars, one goal", va="top", weight="bold", fontsize=14, color=INK)
        fig.text(0.006, 0.012, f"Run {run_id}, 1 seed. Every column has the same held-out starts{'' if level == COURSE else ' at the hardest difficulty'}; only the brain differs. Cars that parked have vanished, cars that failed "
                 "are grey. One wave each: see the evaluation for success rates.", va="bottom", color=INK_2, fontsize=9)
        fig.tight_layout(rect=(0, 0.045, 1, 0.945), h_pad=2.2, w_pad=0.6)
        save(fig, run.plots / "crowd", table.drop(columns="picture"))
    return run.plots / "crowd.png"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    print(draw(parser.parse_args().run))


if __name__ == "__main__":
    main()
