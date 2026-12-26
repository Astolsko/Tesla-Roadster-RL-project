"""A real training that takes half a minute, for the tests that need one. conftest.py makes the fixture known to all of them."""
import pytest
import yaml

from rocketcar import paths
from rocketcar.paths import Run
from rocketcar.train import set_values, train

# Every car drives for 72 seconds, enough for some whole episodes in each summary. A summary is shorter than a buffer, so it holds one update at most.
STEPS, SUMMARY, BUFFER = 24_000, 4000, 5120
GUARD = 4.0     # minutes after which a run that hangs is given up. It takes half a minute, and longer while all tests run side by side or on a slower computer


def small_config(max_steps: int = STEPS) -> dict:
    """Drive as it is really trained, only much shorter."""
    config = yaml.safe_load((paths.ROOT / "configs" / "Drive.yaml").read_text())
    set_values(config, ["rocketcar.cars=10", "rocketcar.practice=0.5", "rocketcar.patience=4", "env_settings.num_envs=2", "behaviors.RocketCar.hyperparameters.batch_size=256",
                        f"behaviors.RocketCar.hyperparameters.buffer_size={BUFFER}", f"behaviors.RocketCar.max_steps={max_steps}",
                        f"behaviors.RocketCar.summary_freq={SUMMARY}", "behaviors.RocketCar.checkpoint_interval=8000"])
    return config


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One short training, shared by the tests of a file."""
    folder = tmp_path_factory.mktemp("project with spaces")
    patch = pytest.MonkeyPatch()
    for name in ("ARTIFACTS", "CHECKPOINTS", "LOGS"):
        patch.setattr(paths, name, folder / name.lower())
    run = Run("short")
    record = train(small_config(), run, seed=3, minutes=GUARD, purpose="test", sample_seconds=2.0)
    yield run, record
    patch.undo()
