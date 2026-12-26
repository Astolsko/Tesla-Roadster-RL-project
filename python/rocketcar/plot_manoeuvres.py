"""Graph the scripted flights recorded by scripts/film_manoeuvres.sh and write the run's meta.json."""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rocketcar.stats import wilson
from rocketcar.style import BLUE, INK, INK_2, REFERENCE, SHADE, save

TITLES = {"hover": "Hover", "wall": "Jump a 4 m wall", "roll": "One full roll", "ceiling": "Stick to a 12 m ceiling"}
WALL_Z, WALL_HEIGHT, CEILING = -10.0, 4.0, 12.0   # ProvingGround in Level.cs


def spans(mask: pd.Series, time: pd.Series):
    """Start and end time of every stretch where the mask is true."""
    m = np.r_[False, mask.to_numpy(), False]
    starts, ends = np.flatnonzero(m[1:] & ~m[:-1]), np.flatnonzero(~m[1:] & m[:-1]) - 1
    return [(time.iloc[a], time.iloc[b]) for a, b in zip(starts, ends)]


def draw(flights: dict[str, pd.DataFrame], results: pd.DataFrame, run_id: str, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.0), sharex="col", sharey="row", height_ratios=(1.35, 1))
    for column, (name, flight) in enumerate(flights.items()):
        height, roll = axes[:, column]
        t = flight["time"]
        mine = results[results["manoeuvre"] == name]
        height.set_title(TITLES[name], loc="left", color=INK, weight="bold", fontsize=12, pad=24)
        height.annotate(f"{mine['passed'].sum()} of {len(mine)} starts passed, {mine['seconds'].mean():.1f} s on average",
                        (0, 1), xytext=(0, 8), xycoords="axes fraction", textcoords="offset points", color=INK_2, fontsize=9)

        if name == "hover":
            height.axhspan(2.75, 3.25, color=SHADE, lw=0, zorder=1)
            height.annotate("allowed: 3 m ± 0.25", (t.max(), 3.25), xytext=(0, 5), textcoords="offset points", ha="right", color=INK_2, fontsize=9)
        if name == "wall":
            over = flight[(flight["z"] - WALL_Z).abs() < 0.5]["time"]
            height.fill_between([over.min(), over.max()], 0, WALL_HEIGHT, color="#9aa3ad", lw=0, zorder=2)
            height.annotate("wall", (over.mean(), 0), xytext=(9, 6), textcoords="offset points", color=INK_2, fontsize=9)
        if name == "ceiling":
            height.axhline(CEILING, **REFERENCE)
            height.annotate("ceiling", (0, CEILING), xytext=(2, 4), textcoords="offset points", color=INK_2, fontsize=9)

        height.plot(t, flight["y"], color=BLUE, lw=2, zorder=3, solid_capstyle="round")
        for start, end in spans(flight["wheels"] >= 3, t):
            height.plot([start, end], [-0.9, -0.9], color=INK, lw=4, solid_capstyle="butt", clip_on=False)
        for angle in (180, 360):
            roll.axhline(angle, **REFERENCE)
        roll.plot(t, flight["roll_deg"], color=BLUE, lw=2, zorder=3, solid_capstyle="round")
        roll.set_xlabel("Time (s)")
        roll.set_xlim(0, None)

    axes[0, 0].set(ylabel="Height of the car's centre (m)", ylim=(-1.4, 13.4), yticks=range(0, 13, 3))
    most_roll = max(f["roll_deg"].max() for f in flights.values())
    axes[1, 0].set(ylabel="Roll since the start (degrees)", ylim=(-25, max(400, most_roll + 20)), yticks=(0, 90, 180, 270, 360))
    axes[1, 0].annotate("upside down", (0, 180), xytext=(4, 4), textcoords="offset points", color=INK_2, fontsize=9)
    axes[1, 0].annotate("full turn", (0, 360), xytext=(4, 4), textcoords="offset points", color=INK_2, fontsize=9)
    low, high = wilson(int(results["passed"].sum()), len(results))
    fig.text(0.008, 0.012, f"Run {run_id}. Scripted pilots, not trained brains. Lines: the first of the {len(results) // 4} random starts of each "
             f"manoeuvre. Black bars: at least 3 wheels on a surface.\nAll four together: {results['passed'].sum()} of {len(results)} flights passed "
             f"(95% Wilson interval {100 * low:.1f} to {100 * high:.0f}%).", color=INK_2, fontsize=8.5, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=2.0, h_pad=1.6)
    data = pd.concat(f.assign(manoeuvre=n)[["manoeuvre", "time", "y", "z", "roll_deg", "wheels"]] for n, f in flights.items())
    save(fig, path, data)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def draw_saved(run: Path) -> pd.DataFrame:
    """The graph again, from the recorded flights. Returns how they went."""
    results = pd.read_csv(run / "data" / "manoeuvres.csv")
    flights = {name: pd.read_csv(run / "data" / f"telemetry_{name}.csv") for name in TITLES}
    draw(flights, results, run.name, run / "plots" / "manoeuvres")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="artifacts/<run_id>")
    run = parser.parse_args().run
    results = draw_saved(run)

    versions = dict(line.split("=", 1) for line in Path("versions.env").read_text().splitlines() if "=" in line and line[0] != "#")
    summary = {}
    for name, group in results.groupby("manoeuvre", sort=False):
        low, high = wilson(int(group["passed"].sum()), len(group))
        summary[name] = {"passed": int(group["passed"].sum()), "flights": len(group), "wilson_95": [round(low, 3), round(high, 3)],
                         "mean_seconds": round(group["seconds"].mean(), 2)}
    meta = {
        "run_id": run.name, "purpose": "prove with scripted pilots that the car can do what the levels will ask",
        "git_commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", "unity", "scripts", "configs", "python")),
        "written": datetime.now().astimezone().isoformat(timespec="seconds"), "seeds": f"1 to {results['seed'].max()} for each manoeuvre",
        "parent_run": None, "reward_weights": None, "cars": 1, "processes": len(TITLES), "physics_hz": 50, "physics_steps_per_decision": 3,
        "unity": versions["UNITY_VERSION"], "ml_agents_commit": versions["ML_AGENTS_COMMIT"], "results": summary,
    }
    (run / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
