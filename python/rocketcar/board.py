"""Opens TensorBoard on all training runs, with the curves that matter pinned at the top. New numbers arrive while a run trains.

    python -m rocketcar.board                # or: make tensorboard
    python -m rocketcar.board --no-browser   # only print the address
"""
import argparse
import json
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

from . import paths

PORT = 6006
PINNED = ("Task/Success", "Task/Past Wall", "Task/Full Roll", "Environment/Cumulative Reward", "Practice/Success", "Curriculum/Difficulty", "Task/Crash", "Task/Timeout",
          "Diagnostics/Explained Variance", "Diagnostics/Approx KL", "Policy/Entropy")
ONLY_AT_WALLS = {"Task/Past Wall", "Task/Full Roll"}      # shown as soon as a run on such a level reports them
OUR_RUNS = r"^(?!3DBall)"          # leaves out the 3DBall test, whose rewards of 100 would flatten every other curve


def address(port: int = PORT) -> str:
    cards = json.dumps([{"plugin": "scalars", "tag": tag} for tag in PINNED], separators=(",", ":"))
    return f"http://localhost:{port}/?pinnedCards={quote(cards)}&runFilter={quote(OUR_RUNS)}&smoothing=0.0#timeseries"


def shows(port: int) -> Path | None:
    """The folder that a TensorBoard on this port shows, or None if there is none."""
    try:
        with urlopen(f"http://localhost:{port}/data/environment", timeout=2) as answer:
            return Path(json.load(answer)["data_location"])
    except (URLError, OSError, ValueError, KeyError):
        return None


def taken(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("localhost", port)) == 0


class Board:
    """A TensorBoard on our runs: the one that is already open, or a new one that ends with this program."""

    def __init__(self, wait: float = 60.0):
        self.process = None
        for self.port in range(PORT, PORT + 10):
            if shows(self.port) == paths.CHECKPOINTS:
                return
            if not taken(self.port):
                break
        else:
            sys.exit(f"Ports {PORT} to {PORT + 9} are all in use by other programs.")
        paths.CHECKPOINTS.mkdir(exist_ok=True)
        paths.LOGS.mkdir(exist_ok=True)
        log = paths.LOGS / "tensorboard.log"
        with log.open("w") as out:
            self.process = subprocess.Popen(
                [str(Path(sys.executable).parent / "tensorboard"), "--logdir", str(paths.CHECKPOINTS), "--host", "localhost", "--port", str(self.port),
                 "--reload_interval", "5", "--samples_per_plugin", "scalars=10000", "--window_title", "Rocket car"], stdout=out, stderr=subprocess.STDOUT)
        deadline = time.time() + wait
        while shows(self.port) is None:
            if self.process.poll() is not None or time.time() > deadline:
                self.close()
                sys.exit(f"TensorBoard did not start. The end of {log}:\n{log.read_text()[-1500:]}")
            time.sleep(0.3)

    @property
    def address(self) -> str:
        return address(self.port)

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=20)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-browser", action="store_true", help="do not open a page")
    args = parser.parse_args()
    board = Board()
    print(f"""TensorBoard is open at http://localhost:{board.port}
With the important curves pinned: {board.address}
To follow a running training, tick "Reload data" once under the gear at the top right.""", flush=True)
    if not args.no_browser:
        webbrowser.open(board.address)
    if board.process is None:
        print("It was already running, so this command ends here.")
        return
    print("Stop it with Ctrl-C.", flush=True)
    try:
        board.process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        board.close()


if __name__ == "__main__":
    main()
