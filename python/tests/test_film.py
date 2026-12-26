"""The film of a level, with the real app and two small untrained brains. Run `make build` first."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rocketcar import film, paths
from rocketcar.paths import CONTROLS, Run

pytestmark = pytest.mark.skipif(not paths.APP.exists(), reason="no build: run `make build`")


def test_every_brain_gets_its_part_at_real_speed_with_true_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path / "with spaces")
    run = Run("filmed")
    run.models.mkdir(parents=True)
    run.meta.write_text(json.dumps({"level": "Drive", "controls": CONTROLS}))
    fixture = paths.ROOT / "unity" / "Assets" / "Tests" / "EditMode" / "Fixtures" / "new_brain.onnx.bytes"
    brains = [{"file": f"RocketCar-{k}.onnx", "steps": k, "minutes": 3.0 * k} for k in range(2)]
    for brain in brains:
        shutil.copy(fixture, run.models / brain["file"])
    (run.models / "brains.json").write_text(json.dumps({"brains": brains}))
    out = film.film("filmed", seconds=1.0)

    counts = pd.read_csv(out.with_suffix(".csv"))
    assert counts.groupby("steps").size().tolist() == [film.FPS, film.FPS] and counts["seconds"].max() == 1.0
    assert (counts["cars"] == 60).all() and (counts["reached"] + counts["failed"] <= 60).all()
    probe = subprocess.run([Path(sys.executable).with_name("ffprobe"), "-v", "error", "-show_entries", "stream=width,height,nb_frames", "-of", "csv=p=0", out], capture_output=True, text=True, check=True)
    hold = round(film.HOLD * film.FPS)
    assert probe.stdout.split() == [f"{film.WIDTH},{film.HEIGHT},{2 * (film.FPS + hold) + film.SHORT.close_ups * film.FPS + hold}"], "a part for each brain, and the last one up close"


def test_a_part_ends_when_nothing_happens_any_more(monkeypatch):
    """Two cars crash, one gets past the zigzag, and the others stand still for a minute."""
    rows = pd.DataFrame({"seconds": [i / 10 for i in range(600)], "reached": 0, "failed": [min(2, i // 50) for i in range(600)], "past_Zigzag": [int(i >= 120) for i in range(600)]})
    files, kept = film.eventful((list(range(600)), list(rows.itertuples(index=False))))
    assert len(files) == len(kept) == 121 + film.IDLE * film.FPS
    assert film.past(kept[0]) == {"Zigzag": 0} and film.past(kept[-1]) == {"Zigzag": 1}
    parked = [row._replace(reached=1) for row in kept]
    assert len(film.eventful((files, kept[:-1] + parked[:1]))[0]) == len(kept), "nothing is cut off while something still happens"


def test_the_caption_counts_in_whole_cars():
    row = pd.DataFrame({"seconds": [4.72], "reached": [23], "failed": [2], "cars": [60]}).itertuples(index=False)
    assert film.score(next(row)) == "4.7 s after the start: 23 of 60 parked, 2 failed"
