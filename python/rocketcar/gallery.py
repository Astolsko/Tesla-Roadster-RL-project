"""Puts everything about a run on one page: its settings, how well it did, its film, and every graph with a sentence on how to read it.

    python -m rocketcar.gallery Drive_s1              # writes artifacts/Drive_s1/README.md
    python -m rocketcar.gallery Drive_s1 --publish    # writes results/runs/Drive_s1/ with copies of the pictures and the film, ready for git

Brains, tables and PDFs stay in artifacts/, which git ignores.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import paths
from .data import COURSE, LEVELS, TIERS, levels_of
from .paths import Run
from .stats import wilson

PUBLISHED = paths.ROOT / "results" / "runs"
PAGES = {"Drive": "drive", "Zigzag": "zigzag", "Wall": "wall", "Roll": "roll", "Loop": "loop", "Ceiling": "ceiling", "Hole": "hole", "Slot": "slot", "CarPark": "car-park", "Traffic": "traffic", COURSE: "course"}    # in docs/levels/
TITLES = {"Wall": "Wall jump", "Roll": "Barrel roll", "Loop": "Ramp and loop", "CarPark": "Car park", COURSE: "Full course"}      # the titles of those pages, where they are not simply the level's name

GRAPHS = {      # every picture that a run can have, in the order of the page
    "At a glance": {
        "sequence": "One drive in one picture: the final brain's car at several moments, from a start that training never used.",
        "crowd": "Sixty cars from the same starts, with brains that have trained for longer and longer.",
        "teaching": "What the brain could do after each exam while other brains taught it.",
        "dashboard": "The whole training on one sheet: reward, success, difficulty, how episodes end, the health of the updates, and speed.",
    },
    "How well it does": {
        "eval_success_vs_steps": "Every saved brain, tested without randomness on starts that training never used. Band: 95% interval.",
        "eval_success_wallclock": "The same, against minutes of training.",
        "success_by_difficulty": "The final brain on many more of those starts. The dashed line is what it needs to pass.",
        "how_far": "How many drives get past each obstacle of the course, for every saved brain.",
        "where_it_ends": "At which obstacle the failed drives of the final brain end, and how.",
        "spawn_heatmap": "Does it matter where the car starts? Success for every part of the start area.",
        "landing_scatter": "Where the car comes to rest, seen from above, and how fast it arrived.",
        "time_to_goal": "How long a successful drive takes.",
        "landing_quality": "How far from the middle it stops, how upright, and how softly it lands.",
    },
    "How it drives": {
        "trajectories": "Fifty test drives, from above and from the side.",
        "through_the_hole": "The cars seen from behind, at the moment they are in the opening: how much room is left at its edges?",
        "over_the_truck": "Fifty overtakings, seen by somebody who rides on the truck.",
        "between_the_pillars": "The paths of many cars through the pillars, and of those that hit one.",
        "behaviour_trace": "One drive in detail: speed, height, tilt, and every command of the brain.",
    },
    "How it learnt": {
        "reward_curve": "Reward per episode. The task gets harder as the car improves, so a flat stretch need not mean standstill.",
        "reward_curve_wallclock": "The same, against minutes of training.",
        "reward_components": "What each term of the reward contributes. All panels share one scale.",
        "outcomes_stacked": "How the episodes end: parked, crashed, fallen, out of time or upside down.",
        "curriculum": "Success in training, and the difficulty that follows it.",
        "learnt_backwards": "From where on the way does each saved brain get to the end? Shows which part was learnt first.",
        "roll_fronts": "From which part of the roll do the cars still try to finish it, and from which do they manage?",
        "obstacles_in_training": "How good the brain is at each obstacle of the course, and how many cars get that far.",
        "worth_of_the_way": "What the critic, the part of the brain that judges situations, expects from each part of the course.",
    },
    "Was the training healthy?": {
        "ppo_health": "How far each update moves the brain, how much it still explores, and how well its critic predicts. Shaded: healthy by rule of thumb.",
        "loss_curves": "The losses of driver and critic. They tell little about success.",
        "value_calibration": "What the critic expected against what really followed. Perfect is the dashed line.",
        "schedules": "Learning rate, clipping and exploration bonus, as they fall to the end of the run.",
        "throughput": "Steps per second, processor and memory.",
    },
}
LIVE = "live"       # only what `make monitor` showed while the run trained; the dashboard shows all of it


def titled(level: str) -> str:
    return TITLES.get(level, level)


def counted(successes: int, episodes: int) -> str:
    low, high = wilson(successes, episodes)
    return f"{successes} of {episodes} ({100 * successes / episodes:.1f}%, 95% interval {100 * low:.1f} to {100 * high:.1f}%)"


def tested(run: Run) -> list[str]:
    """How well the final brain does, as rows of a table."""
    summary = run.data / "eval_summary.csv"
    if not summary.exists():
        return []
    final = pd.read_csv(summary).query("set == 'final'")
    if "level" not in final:
        return [f"| Parked on {tier} | {counted(row.successes, row.episodes)} |" for tier in TIERS for row in final[final["tier"] == tier].itertuples()]
    hard = final[final["tier"] == "hard"].set_index("level")
    return [f"| Parked on {titled(level)}{'' if level == COURSE else ', hard'} | {counted(hard.loc[level, 'successes'], hard.loc[level, 'episodes'])} |" for level in LEVELS if level in hard.index]


def facts(run: Run, folder: Path) -> list[str]:
    """What the run was, as rows of a table. Links are relative to the page's folder."""
    def link(text: str, target: Path) -> str:
        return f"[{text}]({os.path.relpath(target, folder)})" if target.exists() else text

    meta = json.loads(run.meta.read_text())
    level, parent, teachers = meta["level"], meta.get("parent_run"), meta.get("teachers")
    rows = [f"| Level | {link(titled(level), paths.ROOT / 'docs' / 'levels' / (PAGES[level] + '.md')) if level in PAGES else 'all small levels'} |"]
    if len(levels_of(meta)) > 1 and level in PAGES:
        rows.append(f"| Practised beside it | {', '.join(titled(name) for name in levels_of(meta) if name != level)} |")
    if meta.get("purpose"):
        rows.append(f"| Purpose | {meta['purpose']} |")
    if teachers:
        rows.append(f"| Taught by | {', '.join(link(f'`{teacher}`', folder.parent / teacher) for teacher in teachers.values())} |")
    else:
        rows.append(f"| Began with | {'the brain of ' + link(f'`{parent}`', folder.parent / parent) if parent else 'a new brain'} |")
    rows.append(f"| Length | {meta['final_step']:,} steps in {meta['minutes']:.1f} minutes{', then ' + meta['stopped_because'] if meta.get('stopped_because') == 'stopped by hand' else ''} |")
    if meta.get("cars"):
        rows.append(f"| Cars | {meta['cars']} in {meta['processes']} processes |")
    rows.append(f"| Seed | {meta['seed']} |")
    if paid := {name: weight for name, weight in (meta.get("reward_weights") or {}).items() if weight}:
        rows.append(f"| Reward | {', '.join(f'{name} {weight:g}' for name, weight in paid.items())} |")
    return rows


def write(run: Run, folder: Path, pictures: Path, film: Path) -> Path:
    """The page. It names only pictures that are there."""
    shown = {name: path for path in sorted(pictures.glob("*.png")) if (name := path.stem) != LIVE}
    if unknown := set(shown) - {name for section in GRAPHS.values() for name in section}:
        raise KeyError(f"no sentence about {', '.join(sorted(unknown))}: add one to GRAPHS in {Path(__file__).name}")
    lines = [f"# {run.id}", "", "| | |", "|---|---|", *facts(run, folder), *tested(run), ""]
    if film.exists():
        lines += [f"**[The film]({os.path.relpath(film, folder)})** shows sixty cars from the same starts, with brains from untrained to final.", ""]
    for section, graphs in GRAPHS.items():
        if there := [name for name in graphs if name in shown]:
            lines += [f"## {section}", ""]
            for name in there:
                lines += [graphs[name], "", f"![{graphs[name].split('. ')[0].rstrip('.')}]({os.path.relpath(shown[name], folder)})", ""]
    if (index := folder.parents[1] / "README.md").exists() and folder.parent == PUBLISHED:
        lines.append(f"[All results]({os.path.relpath(index, folder)})")
    page = folder / "README.md"
    page.write_text("\n".join(lines).rstrip() + "\n")
    return page


def lighter(picture: Path) -> Image.Image:
    """The picture with 256 colours if nobody can see the difference, as with most graphs. Otherwise with all of its colours."""
    full = Image.open(picture).convert("RGB")
    few = full.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    off = np.abs(np.asarray(full, dtype=np.int16) - np.asarray(few.convert("RGB"), dtype=np.int16)).max(axis=2)
    return few if (off > 8).mean() < 0.001 else full


def publish_picture(picture: Path, to: Path) -> None:
    to.parent.mkdir(parents=True, exist_ok=True)
    lighter(picture).save(to, optimize=True, dpi=Image.open(picture).info.get("dpi", (300, 300)))


def publish(run: Run) -> Path:
    """Copies what is worth showing to others into results/runs/, and writes the page there."""
    folder = PUBLISHED / run.id
    if folder.exists():
        shutil.rmtree(folder)
    for picture in run.plots.glob("*.png"):
        if picture.stem != LIVE:
            publish_picture(picture, folder / picture.name)
    film = folder / "learning.mp4"
    if (run.videos / film.name).exists():
        shutil.copyfile(run.videos / film.name, film)
    return write(run, folder, folder, film)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--publish", action="store_true", help="copy the pictures and the film to results/runs/ and write the page there")
    args = parser.parse_args()
    run = Run(args.run)
    print(publish(run) if args.publish else write(run, run.folder, run.plots, run.videos / "learning.mp4"))


if __name__ == "__main__":
    main()
