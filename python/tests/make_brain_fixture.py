"""Writes the fixture for BrainTests.cs: a small brain, a brand-new one, some observations, and what onnxruntime answers to them.

    python python/tests/make_brain_fixture.py       # only needed again when ML-Agents or the network's structure changes
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import test_ppo_diag
from mlagents.plugins.trainer_type import register_trainer_plugins
from mlagents.torch_utils import torch
from mlagents.trainers.behavior_id_utils import BehaviorIdentifiers
from mlagents.trainers.settings import TrainerSettings

from rocketcar.ppo_diag import DiagPPOTrainer

TARGET = Path(__file__).resolve().parents[2] / "unity" / "Assets" / "Tests" / "EditMode" / "Fixtures"


def main() -> None:
    register_trainer_plugins()
    torch.manual_seed(1)
    np.random.seed(1)
    dice = np.random.default_rng(1)
    settings = TrainerSettings.structure(
        {"trainer_type": "ppo_diag", "network_settings": {"normalize": True, "hidden_units": 24, "num_layers": 3}}, TrainerSettings)
    with tempfile.TemporaryDirectory() as folder:
        trainer = DiagPPOTrainer("RocketCar", 20, settings, True, False, 1, f"{folder}/RocketCar")
        ids = BehaviorIdentifiers.from_name_behavior_id(test_ppo_diag.BEHAVIOR)
        trainer.add_policy(ids, trainer.create_policy(ids, test_ppo_diag.SPEC))
        trainer.model_saver.save_checkpoint("RocketCar", 0)                                # its biases are all zero, and the exporter stores equal arrays only once
        trainer._process_trajectory(test_ppo_diag.rollout(trainer, dice, 200, "a"))      # gives the input scaling something to measure
        with torch.no_grad():
            for weights in trainer.policy.actor.parameters():
                weights.add_(0.3 * torch.randn_like(weights))                              # answers from all over the range, some of them clipped
        trainer.model_saver.save_checkpoint("RocketCar", 1)
        new, model = (Path(folder, "RocketCar", f"RocketCar-{step}.onnx").read_bytes() for step in (0, 1))
    inputs = dice.uniform(-1, 1, (40, 89)).astype(np.float32)
    inputs[::5] *= 12.0       # far enough out for the clamp on the scaled inputs
    outputs, new_outputs = (onnxruntime.InferenceSession(m, providers=["CPUExecutionProvider"]).run(["deterministic_continuous_actions"], {"obs_0": inputs})[0] for m in (model, new))
    assert len({i.name for i in onnx.load_from_string(new).graph.initializer if i.name.endswith(".bias")}) == 2, "the hidden layers of a new brain should share one bias"
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "brain.onnx.bytes").write_bytes(model)       # .bytes, or Unity would import it as a model of its own
    (TARGET / "new_brain.onnx.bytes").write_bytes(new)
    (TARGET / "brain_answers.json").write_text(json.dumps({"inputs": inputs.ravel().tolist(), "outputs": outputs.ravel().tolist(), "newOutputs": new_outputs.ravel().tolist()}))
    print(f"{len(model):,} bytes. Answers from {outputs.min():.2f} to {outputs.max():.2f}, {np.mean(np.abs(outputs) == 1):.0%} of them clipped")


if __name__ == "__main__":
    main()
