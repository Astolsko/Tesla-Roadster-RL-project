"""The page that shows everything about a run."""
import json
import re

import pandas as pd
import pytest
from PIL import Image

from rocketcar import gallery, paths, plots
from rocketcar.paths import Run


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path / "artifacts")
    monkeypatch.setattr(gallery, "PUBLISHED", tmp_path / "results" / "runs")
    run = Run("Wall_s9")
    for folder in (run.plots, run.data, run.videos, run.models):
        folder.mkdir(parents=True)
    run.meta.write_text(json.dumps({"level": "Wall", "parent_run": "Drive_s9", "seed": 9, "final_step": 1234567, "minutes": 12.34, "cars": 200, "processes": 4, "reward_weights": {"success": 1.0, "landing": 0.0, "crash": -0.6}}))
    pd.DataFrame([dict(step=5, tier=tier, episodes=500, successes=n, set=which) for which in ("checkpoint", "final") for tier, n in (("easy", 499), ("hard", 450))]).to_csv(run.data / "eval_summary.csv", index=False)
    for name in ("dashboard", "crowd", "live"):
        Image.new("RGBA", (30, 20), "white").save(run.plots / f"{name}.png")
        (run.plots / f"{name}.pdf").touch()
    (run.videos / "learning.mp4").write_bytes(b"film")
    (run.models / "RocketCar.onnx").touch()
    return run


def links(page) -> list[str]:
    return re.findall(r"\]\(([^)]+)\)", page.read_text())


def test_every_graph_that_can_be_drawn_has_a_sentence():
    drawn = {f.__name__ for name in ("TRAINING", "EVALUATION", "HOLE", "ROAD", "SEVERAL", "CRITIC", "ZIGZAG", "TAUGHT", "PRACTICE", "TRIES") for f in getattr(plots, name)}
    drawn |= {"obstacles_in_training", "reward_curve_wallclock", "eval_success_wallclock", "crowd", "sequence"}
    assert drawn == {name for section in gallery.GRAPHS.values() for name in section}


def test_the_page_shows_what_there_is(run):
    page = gallery.write(run, run.folder, run.plots, run.videos / "learning.mp4")
    text = page.read_text()
    assert "| Parked on hard | 450 of 500 (90.0%, 95% interval 87.1 to 92.3%) |" in text and text.count("| Parked on") == 2
    assert "1,234,567 steps in 12.3 minutes" in text and "`Drive_s9`" in text and "success 1, crash -0.6 |" in text
    assert {"plots/dashboard.png", "plots/crowd.png", "videos/learning.mp4"} <= set(links(page)) and "live.png" not in text
    assert all((run.folder / link).exists() for link in links(page))


def test_publishing_copies_pictures_and_film_but_no_brain_and_no_table(run):
    page = gallery.publish(run)
    assert sorted(f.name for f in page.parent.iterdir()) == ["README.md", "crowd.png", "dashboard.png", "learning.mp4"]
    assert all((page.parent / link).exists() for link in links(page))
    assert gallery.publish(run) == page, "it can be repeated"


def test_a_picture_nobody_has_described_is_an_error(run):
    (run.plots / "surprise.png").touch()
    with pytest.raises(KeyError, match="surprise"):
        gallery.write(run, run.folder, run.plots, run.videos / "learning.mp4")


def test_a_picture_gets_lighter_only_if_it_looks_the_same(tmp_path):
    graph, photo = tmp_path / "graph.png", tmp_path / "photo.png"
    Image.new("RGB", (64, 64), "white").save(graph)
    Image.merge("RGB", [Image.linear_gradient("L").resize((512, 512)).rotate(90 * i) for i in range(3)]).save(photo)
    assert gallery.lighter(graph).mode == "P" and gallery.lighter(photo).mode == "RGB"
