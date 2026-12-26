"""The film of a level being learnt: the same sixty cars at the same starts, with brains from untrained to final.

    python -m rocketcar.film Drive_s1       # writes artifacts/Drive_s1/videos/learning.mp4

First every brain by itself, then four of them side by side, then the last brain with a single car up close. The app draws the
pictures without a window and at a fixed rate, so the film runs at real speed; a drive over the course takes most of a minute, so there
the crowd is shown faster, and the film says so. The starts are held out: training never uses them.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from . import paths
from .crowd_pictures import SEED, age, alone
from .data import COURSE, COURSE_PARTS
from .paths import Run
from .showcase import chosen_from


class Cut(NamedTuple):
    seconds: float      # the longest part for one brain, as time passes for the cars
    fast: float         # how many times as fast as that the crowd is shown
    close_ups: int      # starts of the last brain that are shown up close, one after the other and at real speed


FPS, HOLD = 25, 1.0                     # pictures per second, still picture at the end of a part
SHORT, LONG = Cut(14.0, 1.0, 3), Cut(80.0, 2.5, 1)        # for the small levels, and for the course
IDLE = 3.0                              # s of the film for which a part goes on when nothing happens any more
WIDTH, HEIGHT = 1280, 720
AT_ONCE = 3                             # apps drawing at the same time
FONT = "/System/Library/Fonts/Helvetica.ttc"
DARK, WHITE, GREY = (17, 21, 28, 184), (255, 255, 255), (213, 219, 227)


def record(run: Run, brain: dict, level: str, folder: Path, seconds: float, waves: int = 1, *options, seed: int = SEED, fps: int = FPS) -> tuple[list[Path], list]:
    """Lets one brain play while the app draws it. Returns the pictures and what had happened in each."""
    folder.mkdir(exist_ok=True)
    name = str(brain["steps"])
    frames, log = folder / f"{name}_frames", folder / f"{name}.log"
    command = [paths.binary(), "-batchmode", "--level", level, "--crowd", "1", "--brains", alone(run, brain, folder / name), "--env-seed", seed, "--panels", "0",
               "--waves", waves, "--after", seconds, "--fps", fps, "--record", frames, "-logFile", log, *options]
    code = subprocess.run(list(map(str, command)), stdout=subprocess.DEVNULL, timeout=300).returncode
    files = sorted(frames.glob("*.jpg"))
    if code or not (frames / "crowd.csv").exists():
        raise RuntimeError(f"the app did not finish its film; the end of its log:\n{log.read_text(errors='replace')[-1500:]}")
    table = pd.read_csv(frames / "crowd.csv")
    if len(files) != len(table):
        raise RuntimeError(f"{len(files)} pictures but {len(table)} rows")
    return files, list(table.assign(steps=brain["steps"], minutes=brain["minutes"], age=age(brain["minutes"], run.starts_from)).itertuples(index=False))


def eventful(part: tuple[list, list]) -> tuple[list, list]:
    """Without the end of a part in which nothing happens any more: on the course a car that got stuck stands there until its time is up."""
    files, rows = part
    counts = [(row.reached, row.failed, *past(row).values()) for row in rows]
    last = max((i for i in range(1, len(counts)) if counts[i] != counts[i - 1]), default=0)
    end = last + 1 + round(IDLE * FPS)
    return files[:end], rows[:end]


def past(row) -> dict[str, int]:
    """How many cars have got past each obstacle of the course. Empty on the small levels."""
    return {part: getattr(row, f"past_{part}") for part in COURSE_PARTS if hasattr(row, f"past_{part}")}


def label(picture: Image.Image, title: str, line: str, footer: str = "", size: int = 32, counts: dict[str, int] | None = None) -> Image.Image:
    """Dark strips with two lines at the top, and at their right a small table if there is one, and small print at the bottom."""
    top = Image.new("RGBA", (picture.width, round(2.85 * size)), DARK)
    draw = ImageDraw.Draw(top)
    draw.text((0.9 * size, 0.5 * size), title, WHITE, ImageFont.truetype(FONT, size, index=1))
    draw.text((0.9 * size, 1.75 * size), line, GREY, ImageFont.truetype(FONT, round(0.65 * size)))
    for i, (name, count) in enumerate(reversed((counts or {}).items())):
        middle = picture.width - (1.6 + 2.6 * i) * size
        draw.text((middle, 1.05 * size), str(count), WHITE, ImageFont.truetype(FONT, round(0.85 * size), index=1), anchor="mm")
        draw.text((middle, 2.05 * size), name, GREY, ImageFont.truetype(FONT, round(0.5 * size)), anchor="mm")
    picture.paste(top, (0, 0), top)
    if footer:
        bottom = Image.new("RGBA", (picture.width, 32), DARK)
        ImageDraw.Draw(bottom).text((0.9 * size, 8), footer, GREY, ImageFont.truetype(FONT, 15))
        picture.paste(bottom, (0, picture.height - 32), bottom)
    return picture


def score(row) -> str:
    return f"{row.seconds:.1f} s after the start: {row.reached} of {row.cars} parked" + (f", {row.failed} failed" if row.failed else "")


def single(part, i: int, footer: str) -> bytes:
    files, rows = part
    i = min(i, len(files) - 1)
    return label(Image.open(files[i]).convert("RGB"), rows[i].age, score(rows[i]), footer, counts=past(rows[i])).tobytes()


def alone_up_close(part, i: int, footer: str, starts: int) -> bytes:
    files, rows = part
    i = min(i, len(files) - 1)
    row = rows[i]
    ahead = [name for name, count in past(row).items() if not count]
    state = "parked" if row.reached else "failed" if row.failed else f"next: {'the bay' if ahead[0] == 'Parked' else ahead[0].lower()}" if ahead else "on its way"
    line = f"Start {row.wave} of {starts}: {state}" if starts > 1 else f"{row.seconds:.1f} s after the start: {state}"
    return label(Image.open(files[i]).convert("RGB"), f"{row.age}, up close", line, footer).tobytes()


def together(parts, i: int) -> bytes:
    """Four brains in one picture. One that is done early keeps its last picture."""
    sheet = Image.new("RGB", (WIDTH, HEIGHT))
    for k, (files, rows) in enumerate(parts):
        j = min(i, len(files) - 1)
        picture, row = Image.open(files[j]), rows[j]
        picture.draft("RGB", (WIDTH // 2, HEIGHT // 2))
        sheet.paste(label(picture.convert("RGB").resize((WIDTH // 2, HEIGHT // 2)), row.age, f"{row.reached} of {row.cars} parked", size=20), (k % 2 * WIDTH // 2, k // 2 * HEIGHT // 2))
    draw = ImageDraw.Draw(sheet)
    draw.line((WIDTH // 2, 0, WIDTH // 2, HEIGHT), "white", 4)
    draw.line((0, HEIGHT // 2, WIDTH, HEIGHT // 2), "white", 4)
    return sheet.tobytes()


def film(run_id: str, seconds: float | None = None) -> Path:
    run = Run(run_id)
    run.check_fit()
    level = json.loads(run.meta.read_text())["level"]
    cut = LONG if level == COURSE else SHORT
    seconds = seconds or cut.seconds
    chosen = chosen_from(run).to_dict("records")
    out = run.videos / "learning.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rocketcar_film_") as scratch, ThreadPoolExecutor(AT_ONCE) as apps, ThreadPoolExecutor(4) as artists:
        waiting = [apps.submit(record, run, b, level, Path(scratch), seconds, fps=round(FPS / cut.fast)) for b in chosen]
        close = apps.submit(record, run, chosen[-1], level, Path(scratch) / "close", cut.close_ups * seconds, cut.close_ups, "--crowd-size", 1, "--view", "Chase")
        parts, close = [w.result() for w in waiting], close.result()
        if level == COURSE:
            parts = [eventful(part) for part in parts]
        hold = round(HOLD * FPS)
        about = f"Run {run_id}, " + ("shown at real speed." if level == COURSE else "hardest difficulty.")
        footer = (f"Run {run_id}, shown {cut.fast:g} times as fast." if cut.fast > 1 else about) + " Every brain gets the same starts, which training never used. Parked cars vanish, failed ones turn grey."
        jobs = [(single, part, i, footer) for part in parts for i in range(len(part[0]) + hold)]
        four = [parts[k] for k in np.unique(np.linspace(0, len(parts) - 1, 4).round().astype(int))]
        if len(four) == 4:
            jobs += [(together, four, i) for i in range(max(len(f) for f, _ in four) + 2 * hold)]
        starts = f"{cut.close_ups} starts that training never used." if cut.close_ups > 1 else "A start that training never used."
        jobs += [(alone_up_close, close, i, f"{about} {starts}", cut.close_ups) for i in range(len(close[0]) + hold)]
        encoder = subprocess.Popen([Path(sys.executable).with_name("ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
                                    "-i", "-", "-c:v", "libx264", "-crf", "25", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        for start in range(0, len(jobs), 64):       # a few at a time: a finished picture takes 3 MB
            for picture in artists.map(lambda job: job[0](*job[1:]), jobs[start:start + 64]):
                encoder.stdin.write(picture)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")
        pd.DataFrame([row for _, rows in parts for row in rows])[["steps", "minutes", "seconds", "reached", "failed", "cars"]].to_csv(out.with_suffix(".csv"), index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    print(film(parser.parse_args().run))


if __name__ == "__main__":
    main()
