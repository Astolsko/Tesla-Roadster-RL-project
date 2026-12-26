"""Where everything is kept."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "builds" / "RocketCar.app"
CHECKPOINTS = ROOT / "checkpoints"      # what ML-Agents writes while it trains: checkpoints and TensorBoard logs
ARTIFACTS = Path(os.environ.get("ROCKETCAR_ARTIFACTS") or ROOT / "artifacts")    # what people look at; tests use their own
LOGS = ROOT / "logs"
REWARDS = ROOT / "configs" / "rewards"
COURSE_LAYOUT = ROOT / "configs" / "course_layout.json"      # where everything stands on the full course; `make course` exports it from the app's code

BEHAVIOR = "RocketCar"
CONTROLS = 2      # what the app makes of a brain's answers; the same number as Act.Version in CarCommand.cs, which says what changed
SENSES = {"Roll": 2}      # what the app shows a brain, where that has changed since the first run. 2: whether the roll still lies ahead
LOG_FOLDER = "ROCKETCAR_LOG_FOLDER"    # environment variable through which a run tells the trainer plugin where to log


def whose(name: str) -> str:
    return name + ("'" if name.endswith("s") else "'s")


def binary(app: Path = APP) -> Path:
    return app / "Contents" / "MacOS" / "Rocket Car"


def known_as(level: str, app: str | Path) -> str:
    """What an app calls a level. One that was kept from before the levels got their present names has a list of its own names beside it."""
    names = Path(app).with_name("level_names.json")
    return json.loads(names.read_text()).get(level, level) if names.exists() else level


def log_folder(fallback: str) -> Path:
    """The run's data folder. Training started by hand with mlagents-learn logs next to its other output."""
    return Path(os.environ.get(LOG_FOLDER) or fallback)


class Run:
    """The folders and files of one training run."""

    def __init__(self, run_id: str):
        self.id = run_id
        self.folder = ARTIFACTS / run_id
        self.data, self.plots, self.models, self.videos = (self.folder / n for n in ("data", "plots", "models", "videos"))
        self.checkpoints = CHECKPOINTS / run_id
        self.meta = self.folder / "meta.json"
        self.config = self.folder / "config.yaml"
        self.log = LOGS / f"{run_id}.log"

    def rewards(self, level: str, several: bool = False) -> Path:
        """The weights that this run is paid by on a level. A run on several levels keeps a folder with a file for each."""
        return self.folder / "rewards" / f"{level}.json" if several else self.folder / "rewards.json"

    def check_fit(self) -> None:
        """A brain is only good for the controls and senses it was trained with. Evaluation is always safe: it uses the app that the run kept."""
        meta = json.loads(self.meta.read_text())
        for what, trained, now in (("controls", meta.get("controls", 1), CONTROLS), ("senses", meta.get("senses", 1), SENSES.get(meta.get("level"), 1))):
            if trained != now:
                raise ValueError(f"The brains of {self.id} do not fit this app: they were trained with version {trained} of the car's {what}, and it now has version {now}")

    @property
    def starts_from(self) -> str | None:
        """The level whose brain this run started from, "all levels" for one that has learnt them all, or nothing if it began with a new brain."""
        parent = json.loads(self.meta.read_text()).get("parent_run")
        if not parent:
            return None
        meta = json.loads(Run(parent).meta.read_text())
        return "all levels" if len(meta.get("levels", ())) > 1 else meta["level"]

    def listing(self, brains: list[dict]) -> str:
        """The file from which the app learns which brains it can show."""
        return json.dumps({"run": self.id, "starts_from": self.starts_from, "brains": brains}, indent=1) + "\n"

    @property
    def final_model(self) -> Path:
        return self.models / f"{BEHAVIOR}.onnx"
