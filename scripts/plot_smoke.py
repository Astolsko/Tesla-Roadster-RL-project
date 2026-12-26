"""Turn one smoke-test run into a reward graph, its data and a meta.json. Without --run-dir it only draws the graphs again from the data in --out.

Reads what mlagents-learn wrote and nothing else. The curve is the raw logged values: no smoothing, no
cropping. Exits with an error if the reward has not grown at least fivefold.
"""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REWARD = "Environment/Cumulative Reward"
MAX_REWARD = 100  # 3DBall: 0.1 per decision, 1000 decisions at most
BLUE, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
LIBS = ["mlagents", "mlagents_envs", "torch", "numpy", "grpcio", "protobuf", "onnx", "onnxruntime", "tensorboard"]


def read_scalars(run_dir: Path) -> pd.DataFrame:
    events = next(run_dir.glob("*/events.out.tfevents.*")).parent
    acc = EventAccumulator(str(events), size_guidance={"scalars": 0})
    acc.Reload()
    columns = {}
    for tag in acc.Tags()["scalars"]:
        rows = acc.Scalars(tag)
        columns[tag] = pd.Series([r.value for r in rows], index=[r.step for r in rows])
    df = pd.DataFrame(columns).rename_axis("env_steps")
    walls = {r.step: r.wall_time for r in acc.Scalars(REWARD)}
    df.insert(0, "wall_time", df.index.map(walls))
    return df.reset_index()


def draw(df: pd.DataFrame, x: str, xlabel: str, caption: str, path: Path) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.axhline(MAX_REWARD, color=INK_2, lw=1.1, ls=(0, (6, 4)), zorder=2)
    ax.annotate(f"3DBall maximum: {MAX_REWARD}", (0, MAX_REWARD), xytext=(4, 5), textcoords="offset points", color=INK_2)
    ax.plot(df[x], df[REWARD], color=BLUE, lw=1.6, marker="o", ms=4.5, mec="white", mew=0.8, zorder=3, clip_on=False)

    for row, where, align in ((df.iloc[0], (8, 6), "left"), (df.iloc[-1], (0, -16), "right")):
        ax.annotate(f"{row[REWARD]:.1f}", (row[x], row[REWARD]), xytext=where, textcoords="offset points",
                    color=INK, ha=align, weight="bold")

    ax.set(xlim=(0, None), ylim=(0, 112), xlabel=xlabel, ylabel="Mean cumulative reward per episode")
    if x == "env_steps":
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.set_title("3DBall learns from a command-line build", loc="left", color=INK, weight="bold", fontsize=12, pad=14)
    fig.text(0.01, 0.01, caption, color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def draw_saved(out: Path) -> pd.DataFrame:
    """Both graphs, from what is kept in artifacts/. Returns the points of the curve."""
    meta = json.loads((out / "meta.json").read_text())
    curve = pd.read_csv(out / "data" / "training_scalars.csv").dropna(subset=[REWARD])
    curve[["env_steps", "minutes", REWARD]].to_csv(out / "plots" / "reward_curve.csv", index=False)
    caption = (f"Run {meta['run_id']}, 1 seed ({meta['seed']}). Raw logged values, one point per "
               f"{meta['config']['behaviors']['3DBall']['summary_freq']:,} steps, no smoothing.")
    draw(curve, "env_steps", "Environment steps", caption, out / "plots" / "reward_curve")
    draw(curve, "minutes", "Wall-clock time (minutes)", caption, out / "plots" / "reward_curve_wallclock")
    return curve


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, help="what mlagents-learn wrote")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    if not args.run_dir:
        draw_saved(args.out)
        return

    run_id = args.run_dir.name
    plots, data = args.out / "plots", args.out / "data"
    plots.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)

    timers = json.loads((args.run_dir / "run_logs" / "timers.json").read_text())["metadata"]
    start, end = float(timers["start_time_seconds"]), float(timers["end_time_seconds"])
    config = yaml.safe_load((args.run_dir / "configuration.yaml").read_text())

    df = read_scalars(args.run_dir)
    df.insert(1, "minutes", (df["wall_time"] - start) / 60)
    df.to_csv(data / "training_scalars.csv", index=False)

    curve = df.dropna(subset=[REWARD])
    first, last = curve.iloc[0], curve.iloc[-1]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    models = sorted(str(m) for m in args.run_dir.glob("*.onnx"))
    meta = {
        "run_id": run_id, "purpose": "toolchain smoke test on the bundled 3DBall example",
        "git_commit": commit, "seed": args.seed, "parent_run": None, "reward_weights": None,
        "agents_per_process": 12, "processes": config["env_settings"]["num_envs"],
        "start": datetime.fromtimestamp(start).astimezone().isoformat(timespec="seconds"),
        "end": datetime.fromtimestamp(end).astimezone().isoformat(timespec="seconds"),
        "minutes": round((end - start) / 60, 2), "env_steps": int(last["env_steps"]),
        "steps_per_second_overall": round(last["env_steps"] / (end - start)),
        "reward_first": round(first[REWARD], 3), "reward_last": round(last[REWARD], 3), "reward_max_possible": MAX_REWARD,
        "models": models, "python": platform.python_version(), "machine": platform.platform(),
        "libraries": {lib: version(lib) for lib in LIBS}, "config": config,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    draw_saved(args.out)

    ratio = last[REWARD] / first[REWARD]
    print(f"{run_id}: reward {first[REWARD]:.2f} -> {last[REWARD]:.2f} ({ratio:.0f}x) over {int(last['env_steps']):,} steps "
          f"in {(end - start) / 60:.1f} min; {len(models)} onnx model(s)")
    ok = ratio >= 5 and bool(models)
    print("PASS" if ok else "FAIL: the reward has not grown fivefold, or no brain was saved")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
