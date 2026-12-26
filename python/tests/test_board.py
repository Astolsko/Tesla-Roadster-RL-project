"""The page with the live curves, with a real TensorBoard: it opens, follows a run that is still writing, and is never started twice."""
import json
import time
from urllib.error import HTTPError
from urllib.parse import quote, unquote
from urllib.request import urlopen

from torch.utils.tensorboard import SummaryWriter

from rocketcar import board, paths


def steps_shown(port: int, run: str, tag: str) -> list[int]:
    try:
        with urlopen(f"http://localhost:{port}/data/plugin/scalars/scalars?tag={quote(tag, safe='')}&run={quote(run, safe='')}", timeout=5) as answer:
            return [step for _, step, _ in json.load(answer)]
    except HTTPError:          # it has not read this run yet
        return []


def wait_for(steps: list[int], port: int, seconds: float = 25.0) -> list[int]:
    deadline = time.time() + seconds
    while (shown := steps_shown(port, "Drive_test/RocketCar", "Task/Success")) != steps and time.time() < deadline:
        time.sleep(0.3)
    return shown


def test_curves_arrive_while_a_run_writes_them(tmp_path, monkeypatch):
    for name in ("CHECKPOINTS", "LOGS"):
        monkeypatch.setattr(paths, name, tmp_path / "project with spaces" / name.lower())
    run = SummaryWriter(paths.CHECKPOINTS / "Drive_test" / "RocketCar")
    run.add_scalar("Task/Success", 0.1, 1000)
    run.flush()
    first = board.Board()
    try:
        assert first.process and board.shows(first.port) == paths.CHECKPOINTS
        assert wait_for([1000], first.port) == [1000]
        run.add_scalar("Task/Success", 0.9, 2000)
        run.flush()
        assert wait_for([1000, 2000], first.port) == [1000, 2000], "new numbers must arrive while it is open"

        second = board.Board()
        assert second.process is None and second.port == first.port, "one is enough"
        second.close()
        assert board.shows(first.port) == paths.CHECKPOINTS, "only the one that started it may end it"
    finally:
        first.close()
    assert board.shows(first.port) is None


def test_the_address_pins_the_curves_that_matter():
    link = unquote(board.address(6008))
    assert link.startswith("http://localhost:6008/") and all(json.dumps(tag) in link for tag in board.PINNED)
