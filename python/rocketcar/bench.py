"""Finds the setting that trains fastest on this Mac: how many Unity processes, cars, which time scale and device.

    python -m rocketcar.bench            # 13 minutes; nothing else heavy may run

Every setting is a real training of the first level, Drive. The clock starts at the trainer's first update, when everything is warm, and stops at
an update as well, so that collecting and learning are both counted in the right proportion. A setting that would give a car
fewer than 64 steps in an update gets a larger buffer, as it would in a real run.
"""
import argparse
import csv
import json
import math
import shutil
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import meta, paths
from .paths import Run
from .style import BLUE, INK, INK_2, SEQUENTIAL, save
from .train import MIN_STEPS_PER_CAR, train

FOLDER = paths.ARTIFACTS / "benchmark"
SECONDS = 27.0

# (processes, cars in each, time scale, device). First the grid at one time scale, then the others around the middle of it.
GRID = [(n, cars, 20, "cpu") for n in (1, 2, 4, 6) for cars in (25, 50, 100, 200)]
SCALES = [(4, 100, scale, "cpu") for scale in (5, 10)]
DEVICE = [(4, 100, 20, "mps")]


def measure(processes: int, cars: int, scale: float, device: str, seconds: float = SECONDS, extra: tuple = ()) -> dict:
    config = yaml.safe_load((paths.ROOT / "configs" / "Drive.yaml").read_text())
    config["rocketcar"]["cars"] = cars
    config["env_settings"]["num_envs"] = processes
    config["engine_settings"]["time_scale"] = scale
    config["torch_settings"]["device"] = device
    hyper = config["behaviors"][paths.BEHAVIOR]["hyperparameters"]
    needed = processes * cars * MIN_STEPS_PER_CAR
    if hyper["buffer_size"] < needed:
        hyper["buffer_size"] = math.ceil(needed / hyper["batch_size"]) * hyper["batch_size"]
    run = Run(f"bench/{processes}x{cars}_t{scale:g}_{device}")
    for folder in (run.folder, run.checkpoints):
        if folder.exists():
            shutil.rmtree(folder)       # an earlier benchmark's
    record = train(config, run, seed=1, minutes=(seconds + 9.0) / 60, purpose="benchmark", sample_seconds=3.0, extra_env_args=extra)

    updates = pd.read_csv(run.data / "updates.csv")
    system = pd.read_csv(run.data / "system.csv")
    first, last = updates.iloc[0], updates.iloc[-1]
    if len(updates) < 2:
        raise RuntimeError(f"{run.id}: only {len(updates)} updates in {seconds:g} s; measure for longer")
    busy = system[system["minutes"] * 60 >= first["time"] - record["started_unix"]]
    return {"processes": processes, "cars_per_process": cars, "cars": processes * cars, "time_scale": scale, "device": device,
            "buffer_size": hyper["buffer_size"], "updates": len(updates) - 1,
            "steps_per_second": round((last["step"] - first["step"]) / (last["time"] - first["time"]), 1),
            "updating_share": round(updates["seconds"].iloc[1:].sum() / (last["time"] - first["time"]), 3),
            "run_memory_gb": busy["run_memory_gb"].max(), "memory_used_gb": busy["memory_used_gb"].max(), "swap_gb": busy["swap_gb"].max(),
            "cpu_percent": round(busy["cpu_percent"].mean(), 1), "run_cores": round(busy["run_cores"].mean(), 2),
            "ended_because": record["stopped_because"]}


def draw(rows: pd.DataFrame) -> None:
    seconds = json.loads((FOLDER / "meta.json").read_text())["seconds_each"]
    fig, (grid, scale, device) = plt.subplots(1, 3, figsize=(12, 4.6), width_ratios=(2.3, 1, 0.8))
    middle = rows.query("time_scale == 20 and device == 'cpu'")
    table = middle.pivot(index="processes", columns="cars_per_process", values="steps_per_second")
    grid.pcolormesh(table.to_numpy(), cmap=SEQUENTIAL, vmin=0.6 * table.min().min(), vmax=table.max().max(), edgecolor="white", lw=2)
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        grid.text(j + 0.5, i + 0.5, f"{v:,.0f}", ha="center", va="center", fontsize=11, color="white" if v > 0.6 * table.max().max() else INK)
    grid.set_xticks(np.arange(len(table.columns)) + 0.5, table.columns)
    grid.set_yticks(np.arange(len(table.index)) + 0.5, table.index)
    grid.set(xlabel="Cars in each process", ylabel="Unity processes")
    grid.grid(False)
    for ax, names, chosen in ((scale, ("5", "10", "20"), rows.query("processes == 4 and cars_per_process == 100 and device == 'cpu'").sort_values("time_scale")),
                              (device, ("cpu", "mps (GPU)"), rows.query("processes == 4 and cars_per_process == 100 and time_scale == 20").sort_values("device"))):
        ax.bar(range(len(names)), chosen["steps_per_second"], width=0.45, color=BLUE, zorder=2)
        for i, v in enumerate(chosen["steps_per_second"]):
            ax.annotate(f"{v:,.0f}", (i, v), xytext=(0, 5), textcoords="offset points", ha="center", color=INK, fontsize=9.5)
        ax.set_xticks(range(len(names)), names)
        ax.set(ylim=(0, max(13000, 1.18 * rows["steps_per_second"].max())), xlim=(-0.6, len(names) - 0.4))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    scale.set_xlabel("Time scale, 4 × 100 cars")
    device.set_xlabel("Network on, 4 × 100 cars")
    for ax, text in ((grid, "Processes and cars"), (scale, "Time scale"), (device, "Device")):
        ax.set_title(text, loc="left", fontsize=10.5, color=INK, pad=8)
    fig.text(0.01, 0.975, "Training speed on this Mac, in agent steps per second", va="top", weight="bold", fontsize=13, color=INK)
    fig.text(0.01, 0.02, f"Run benchmark, 1 seed. Each number comes from about {seconds:.0f} seconds of real training on the level Drive, from the first update to the last, so learning is included. "
             "Differences below about 2% are noise.", color=INK_2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93), w_pad=2.5)
    save(fig, FOLDER / "plots" / "benchmark", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=SECONDS, help="for each setting")
    parser.add_argument("--only", choices=("grid", "scales", "device"), help="measure one part and keep the other results")
    parser.add_argument("--draw", action="store_true", help="only draw the results that are there")
    args = parser.parse_args()
    if args.draw:
        return draw(pd.read_csv(FOLDER / "data" / "benchmark.csv"))
    paths.CHECKPOINTS = paths.ROOT / "checkpoints_bench"      # apart from the real runs, which TensorBoard shows
    settings = {"grid": GRID, "scales": SCALES, "device": DEVICE}
    chosen = settings[args.only] if args.only else GRID + SCALES + DEVICE
    FOLDER.joinpath("data").mkdir(parents=True, exist_ok=True)
    path = FOLDER / "data" / "benchmark.csv"
    old = pd.read_csv(path).to_dict("records") if args.only and path.exists() else []
    key = ("processes", "cars_per_process", "time_scale", "device")
    rows = [row for row in old if tuple(row[k] for k in key) not in chosen]
    started, code = time.time(), meta.code()
    for i, setting in enumerate(chosen, 1):
        row = measure(*setting, args.seconds)
        rows.append(row)
        print(f"[{i}/{len(chosen)}] {setting}: {row['steps_per_second']:,.0f} steps/s, {row['run_memory_gb']:.1f} GB", flush=True)
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, list(row))
            writer.writeheader()
            writer.writerows(rows)
    (FOLDER / "meta.json").write_text(json.dumps({
        "run_id": FOLDER.name, "purpose": "find the fastest stable training setting on this Mac", **code,
        "ended": meta.now(), "minutes": round((time.time() - started) / 60, 1), "level": "Drive", "seed": 1, "seconds_each": args.seconds,
        "versions": meta.versions(), "machine": meta.machine()}, indent=2) + "\n")
    if len(rows) < len(GRID + SCALES + DEVICE):
        return print(f"The numbers are in {path}. The graph needs all parts, so measure once without --only.")
    draw(pd.DataFrame(rows))
    print(f"Results are in {FOLDER}")


if __name__ == "__main__":
    sys.exit(main())
