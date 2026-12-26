"""The questions to the critic of Roll, on invented numbers."""
import numpy as np
import pandas as pd
import pytest
import torch
from mlagents.trainers.settings import NetworkSettings
from mlagents.trainers.torch_entities.networks import ValueNetwork
from mlagents_envs.base_env import DimensionProperty, ObservationSpec, ObservationType

from rocketcar import critic


@pytest.mark.parametrize("layers, units", ((3, 256), (2, 64)))
def test_a_saved_critic_answers_like_the_one_that_was_trained(tmp_path, layers, units):
    network = ValueNetwork(["extrinsic"], [ObservationSpec((89,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "obs_0")], NetworkSettings(normalize=True, hidden_units=units, num_layers=layers))
    dice = np.random.default_rng(0)
    seen = dice.normal(0.3, 2.0, (50, 89)).astype(np.float32)
    normalizer = network.network_body.processors[0].normalizer
    normalizer.update(torch.as_tensor(seen))
    torch.save({"Optimizer:critic": network.state_dict()}, tmp_path / "saved.pt")
    with torch.no_grad():
        expected = network.critic_pass([torch.as_tensor(seen)])[0]["extrinsic"].numpy()
    assert np.allclose(critic.critic(tmp_path / "saved.pt")(seen), expected, atol=1e-6) and expected.std() > 0


def test_later_rewards_count_less_and_waiting_goes_on_for_ever():
    assert critic.worth(np.array([0.0, 0.0, 1.0]), cut_off=False) == pytest.approx([0.995 ** 2, 0.995, 1.0])
    assert critic.worth(np.array([0.0]), cut_off=True) == pytest.approx([-0.5 * 0.06 / 20 * 0.995 / 0.005])
    waiting = critic.worth(np.full(300, -0.5 * 0.06 / 20), cut_off=True)
    assert waiting == pytest.approx(np.full(300, -0.3), abs=1e-6), "being cut off changes nothing for a car that only waits"


def test_only_upright_cars_in_the_air_behind_the_wall_are_asked_about():
    def drive(number, turns, practice=False, **other):
        """Ten decisions in the air from z = -5 to 7 while turning over, seen five more times behind the wall."""
        n = 15
        angle = np.concatenate([np.linspace(0, turns, 10), np.full(5, turns)]) * 2 * np.pi
        return pd.DataFrame({"z": np.concatenate([np.linspace(-5, 5, 10), np.linspace(5, 8, 5)]), "height": 4.0, "up": np.cos(angle), "spin": np.gradient(angle) / critic.DECISION, "wheels": 0.0,
                             "critic": 0.5, "worth": float(number), "drive": number, "practice": practice, **other})
    given = drive(4, 0, practice=True).assign(z=np.linspace(4, 8, 15))
    steps = pd.concat([drive(0, 0), drive(1, 1), drive(2, -1), drive(3, 0, wheels=4.0), given, drive(5, 0, practice=True), drive(6, 0.5), drive(7, 0, height=0.4)], ignore_index=True)
    cars = critic.behind_the_wall(steps)
    assert dict(zip(cars["drive"], cars["car"])) == {0: "has not rolled", 1: "has rolled", 2: "has rolled", 4: "has rolled"}, "3 and 7 are on the ground, 5 is given nothing and says nothing, 6 is upside down"
    assert (cars["worth"] == cars["drive"]).all()


def test_only_runs_with_a_roll_can_be_asked(tmp_path, monkeypatch):
    from rocketcar.paths import Run
    monkeypatch.setattr("rocketcar.paths.ARTIFACTS", tmp_path)
    run = Run("other")
    run.folder.mkdir()
    run.meta.write_text('{"level": "Wall"}')
    with pytest.raises(ValueError, match="only the level Roll asks for one"):
        critic.ask(run, 1e6)
