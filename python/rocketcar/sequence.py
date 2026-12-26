"""One drive in one picture: the car at several moments of its way, and below it how it turns over, step by step.

    python -m rocketcar.sequence Roll_s1     # writes artifacts/Roll_s1/plots/sequence.png

The app films one car with the final brain from a start that training never used. The camera stands still, so whatever differs from the
empty scene is the car or its shadow, or the green marker of the goal, which jumps to the next goal on the way.

The full course is too large for one such picture. There a camera follows the car, and it is shown on each of the obstacles.
"""
import argparse
import json
import tempfile
from itertools import groupby
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from . import film
from .crowd_pictures import SEED
from .data import COURSE, COURSE_PARTS
from .paths import Run
from .showcase import chosen_from
from .style import INK, INK_2, save

WIDTH, FPS, SECONDS = 3840, 25, 30.0
SMALL = 4                       # the car is looked for in pictures this much smaller, because a whole drive in full size would fill the memory
TRIES = 5                       # starts, until one drive succeeds
VISIBLE = 26                    # out of 255: a pixel that differs by more from the empty scene shows the car or its shadow
CLOSE = 0.042                   # half of a close-up, as a share of the picture's width: a car with a little room around it
STEP = 45                       # degrees that the car has turned over between two close-ups
# How many goals a car on the course has just reached when it shows best on an obstacle: between the pillars, at the end of the ramp, at the top of the loop, and
# on the others where they are passed.
SHOWN_AT = {"Zigzag": 2, "Ramp": 4, "Loop": 8, **{part: goal + 1 for part, goal in COURSE_PARTS.items() if part not in ("Zigzag", "Ramp", "Loop")}}


def load(file: Path, smaller: int = 1) -> np.ndarray:
    picture = Image.open(file)
    picture.draft("RGB", (picture.width // smaller, picture.height // smaller))
    return np.asarray(picture.convert("RGB"))


def goal_marker(picture: np.ndarray) -> np.ndarray:
    """Where the ring and the beam of a goal are, the only green things in the picture."""
    red, green, blue = (picture[..., i].astype(int) for i in range(3))
    return (green > red + 40) & (green > blue + 8)


def grown(mask: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))) > 0


def without_marker(picture: np.ndarray) -> np.ndarray:
    """The scene with the goal's marker painted over by what is to the left of it."""
    marker = grown(goal_marker(picture), 5)
    source = np.maximum.accumulate(np.where(marker, 0, np.arange(picture.shape[1])), axis=1)
    return np.take_along_axis(picture, source[..., None], axis=1)


def empty_scene(files: list[Path], smaller: int = 1, at_most: int = 9) -> np.ndarray:
    """The scene without the car, which covers no place for half of the time, and without any goal's marker. Each picture loses its marker first:
    where a marker stands for a while and then a car, there would be no half that agrees."""
    some = np.unique(np.linspace(0, len(files) - 1, at_most).round().astype(int))
    return np.median(np.stack([without_marker(load(files[i], smaller)) for i in some]), axis=0).astype(np.uint8)


def where_the_car_is(frame: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """Takes the scene without any marker, so that neither a marker that has gone nor a new one looks like the car, and a car in front of one is found whole."""
    different = (np.abs(frame.astype(int) - empty).max(axis=2) > VISIBLE) & ~grown(goal_marker(frame), 3)
    different = Image.fromarray(different.astype(np.uint8) * 255)
    return np.asarray(different.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(9))) > 0


def side_by_side(places: list[np.ndarray]) -> list[int]:
    """As many frames as fit without two cars covering each other, counted back from the last one."""
    chosen, taken = [], np.zeros_like(places[0])
    for i in range(len(places) - 1, -1, -1):
        if places[i].any() and not (places[i] & taken).any():
            chosen.append(i)
            taken |= places[i]
    return chosen[::-1]


def expose(frames: list[np.ndarray], empty: np.ndarray, places: list[np.ndarray]) -> np.ndarray:
    picture = empty.astype(float)
    for frame, place in zip(frames, places):
        soft = np.asarray(Image.fromarray(place.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(1.5)))[..., None] / 255
        picture = picture * (1 - soft) + frame * soft
    return picture.round().astype(np.uint8)


def turns(turned: np.ndarray) -> list[int]:
    """The frames in which the car has turned over by another 45 degrees, forwards or back, from the last level one to the first level one. None for a car that stays upright."""
    stretches = [(step, [i for i, _ in frames]) for step, frames in groupby(enumerate(np.round(turned / STEP).astype(int)), key=lambda pair: pair[1])]
    if max(step for step, _ in stretches) < 2:
        return []
    chosen = [min(frames, key=lambda i: abs(turned[i] - STEP * step)) for step, frames in stretches]
    for end, first_or_last in ((0, -1), (-1, 0)):
        step, frames = stretches[end]
        chosen[end] = ([i for i in frames if abs(turned[i] - STEP * step) < 5] or [chosen[end]])[first_or_last]
    return [int(i) for i in chosen]


def top_and_bottom(place: np.ndarray, x: int, y: int) -> tuple[int, int]:
    """The rows between which the car around this point is, without its shadow further down."""
    covered = place[:, max(0, x - 40):x + 40].any(axis=1)
    top = bottom = y
    while top > 0 and covered[top - 1]:
        top -= 1
    while bottom < len(covered) - 1 and covered[bottom + 1]:
        bottom += 1
    return top, bottom


def beside(x: int, roof: int, belly: int, half: int, size: tuple[int, int], taken: np.ndarray) -> tuple[int, int]:
    """The middle of a label next to a car: above it, below it, or at its sides, wherever it covers the least."""
    wide, high = size
    places = [(x, roof - high), (x, belly + high), (x - half - wide // 2, (roof + belly) // 2), (x + half + wide // 2, (roof + belly) // 2)]

    def covers(place: tuple[int, int]) -> float:
        left, top = max(0, place[0] - wide // 2), max(0, place[1] - high // 2)
        return float(taken[top:top + high, left:left + wide].mean())
    return min(places, key=lambda p: round(covers(p), 2))       # the first of those that cover equally little


def close_up(picture: np.ndarray, x: float, y: float) -> np.ndarray:
    """A square with the car in its middle. x and y are shares of the picture's width and height."""
    half = round(CLOSE * picture.shape[1])
    left = int(np.clip(x * picture.shape[1] - half, 0, picture.shape[1] - 2 * half))
    top = int(np.clip(y * picture.shape[0] - half, 0, picture.shape[0] - 2 * half))
    return picture[top:top + 2 * half, left:left + 2 * half]


def record(run: Run, brain: dict, level: str, folder: Path) -> tuple[list[Path], pd.DataFrame, int]:
    """The pictures of the first drive that succeeds, until the car has parked, and the seed of its start."""
    seconds, view = (film.LONG.seconds, ("Chase", "--width", 1920)) if level == COURSE else (SECONDS, ("Still", "--width", WIDTH))
    for seed in range(SEED, SEED + TRIES):
        files, rows = film.record(run, brain, level, folder / str(seed), seconds, 1, "--crowd-size", 1, "--view", *view, seed=seed, fps=FPS)
        rows = pd.DataFrame(rows)
        if rows["reached"].iloc[-1]:
            end = rows["reached"].idxmax() + 1
            return files[:end], rows[:end], seed
    raise RuntimeError(f"none of {TRIES} drives succeeded")


def over_the_course(run: Run, brain: dict) -> Path:
    """One picture for each obstacle, all from the same drive."""
    with tempfile.TemporaryDirectory(prefix="rocketcar_sequence_") as scratch:
        files, rows, seed = record(run, brain, COURSE, Path(scratch))
        shown = [int((rows["first_stage"] >= goals).idxmax()) for goals in SHOWN_AT.values()]
        wide, edge, gap, title = 16.0, 0.1, 0.09, 0.3          # inches
        w = (wide - 2 * edge - 3 * gap) / 4
        h = w * 9 / 16
        high = 0.45 + 2 * (title + h) + gap + 0.35
        fig = plt.figure(figsize=(wide, high))
        for k, (part, i) in enumerate(zip(SHOWN_AT, shown)):
            row, column = divmod(k, 4)
            ax = fig.add_axes(((edge + column * (w + gap)) / wide, 1 - (0.45 + title + h + row * (title + h + gap)) / high, w / wide, h / high))
            ax.imshow(load(files[i]), interpolation="antialiased")
            ax.set_axis_off()
            ax.set_title(f"{'Car park' if part == 'Parked' else part}, after {rows['seconds'].iloc[i]:.1f} s", loc="left", color=INK, fontsize=11, pad=5)
    fig.text(edge / wide, 1 - 0.1 / high, "One drive over the whole course", va="top", weight="bold", fontsize=14, color=INK)
    fig.text(edge / wide, 0.08 / high, f"Run {run.id}, final brain, a start that training never used (seed {seed}). The seconds count from the start.", va="bottom", color=INK_2, fontsize=9)
    save(fig, run.plots / "sequence", rows.iloc[shown].assign(shown=list(SHOWN_AT), seed=seed)[["shown", "seed", "steps", "seconds", "first_stage"]])
    return run.plots / "sequence.png"


def draw(run_id: str) -> Path:
    run = Run(run_id)
    run.check_fit()
    level = json.loads(run.meta.read_text())["level"]
    brain = chosen_from(run).iloc[-1].to_dict()
    if level == COURSE:
        return over_the_course(run, brain)
    with tempfile.TemporaryDirectory(prefix="rocketcar_sequence_") as scratch:
        files, rows, seed = record(run, brain, level, Path(scratch))
        rows["turned"] = np.abs(np.unwrap(rows["first_roll"], period=360))
        moving = files[: -round(FPS * 0.9)]         # at the end it stands still for a second
        small = empty_scene(moving, SMALL, 25)
        chosen = side_by_side([where_the_car_is(load(f, SMALL), small) for f in files])
        frames, empty = [load(files[i]) for i in chosen], empty_scene(moving)
        goals = [load(files[0]), load(files[-1])]
        rolling = turns(rows["turned"].to_numpy()) if level != "Loop" else []       # round a loop a car turns over its nose, not sideways
        close = [close_up(load(files[i]), rows["first_x"].iloc[i], rows["first_y"].iloc[i]) for i in rolling]
    places = [where_the_car_is(f, empty) for f in frames]
    for frame in goals:                             # the scene shows every goal of the way
        empty[goal_marker(frame)] = frame[goal_marker(frame)]
    picture = expose(frames, empty, places)
    taken = np.any(places, axis=0)

    rows_used, columns_used = np.nonzero(taken.any(axis=1))[0], np.nonzero(taken.any(axis=0))[0]
    margin = round(0.025 * WIDTH)
    left, right = max(0, columns_used.min() - margin), min(WIDTH, columns_used.max() + margin)
    top, bottom = max(0, rows_used.min() - 2 * margin), min(len(empty), rows_used.max() + margin)
    wide, high = 13.0, 13.0 * (bottom - top) / (right - left)
    strip = wide / max(8, len(close)) if close else 0.0
    fig = plt.figure(figsize=(wide, high + strip + 1.05 + 0.35 * bool(close)))
    total = fig.get_figheight()
    ax = fig.add_axes((0.005, 1 - (0.5 + high) / total, 0.99, high / total))
    ax.imshow(picture, interpolation="antialiased")
    text = tuple(round(points / 72 / wide * (right - left)) for points in (26, 11))       # how much of the picture a label takes
    for i, place in zip(chosen, places):
        x, y = (int(v * size) for v, size in ((rows["first_x"].iloc[i], WIDTH), (rows["first_y"].iloc[i], len(empty))))
        roof, belly = top_and_bottom(place, x, y)
        body = np.nonzero(place[roof:belly + 1, max(0, x - text[0] * 4):x + text[0] * 4].any(axis=0))[0]
        at = beside(x, roof, belly, (body.max() - body.min()) // 2 if len(body) else 0, text, taken)
        ax.text(*at, f"{rows['seconds'].iloc[i]:.1f} s", ha="center", va="center", color=INK, fontsize=9)
        taken[max(0, at[1] - text[1] // 2):at[1] + text[1] // 2, max(0, at[0] - text[0] // 2):at[0] + text[0] // 2] = True
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_axis_off()
    for k, (i, square) in enumerate(zip(rolling, close)):
        ax = fig.add_axes((0.005 + k * strip * 0.99 / wide, 0.55 / total, 0.96 * strip / wide, 0.96 * strip / total))
        ax.imshow(square, interpolation="antialiased")
        ax.set_axis_off()
        ax.set_title(f"{rows['turned'].iloc[i]:.0f}°  after {rows['seconds'].iloc[i]:.2f} s", loc="left", color=INK_2, fontsize=8.5, pad=3)
    fig.text(0.006, 1 - 0.12 / total, "One drive in one picture", va="top", weight="bold", fontsize=14, color=INK)
    fig.text(0.006, 0.1 / total, f"Run {run_id}, final brain, hardest difficulty, a start that training never used (seed {seed}). The same car at {len(chosen)} moments; the seconds count from the start."
             + (" Below: how far it has turned over sideways." if close else ""), va="bottom", color=INK_2, fontsize=9)
    table = pd.concat([rows.iloc[chosen].assign(shown="in the picture"), rows.iloc[rolling].assign(shown="close up")])
    save(fig, run.plots / "sequence", table.assign(seed=seed)[["shown", "seed", "steps", "seconds", "turned", "first_x", "first_y"]].rename(columns={"first_x": "x_in_picture", "first_y": "y_in_picture"}))
    return run.plots / "sequence.png"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    print(draw(parser.parse_args().run))


if __name__ == "__main__":
    main()
