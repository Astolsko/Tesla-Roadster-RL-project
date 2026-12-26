"""One brain taught by others: the parts that need no app. The whole of it is tried in test_evaluation.py."""
import numpy as np
import onnxruntime
import pytest
import torch
from mlagents.trainers.ppo.trainer import get_gae

from rocketcar import teach


def test_a_situation_is_worth_what_ppo_would_say():
    """The critic is taught with the same reckoning that PPO goes on with. ML-Agents gets the rewards that follow each situation, we get those since the one before."""
    dice = np.random.default_rng(0)
    paid, worth, length = dice.normal(size=17).astype(np.float32), dice.normal(size=17).astype(np.float32), np.array([6, 11])
    result, counts = teach.followed(paid, worth, length, np.array([2, 1]), gamma=0.98, lam=0.9)
    assert counts.sum() == 15 and not counts[5] and not counts[16], "nothing follows the last situation of a drive"
    for first, last, beyond in ((0, 5, 0.0), (6, 16, worth[16])):         # one ended for good, the other was only cut off
        expected = get_gae(paid[first + 1:last + 1], worth[first:last], value_next=beyond, gamma=0.98, lambd=0.9) + worth[first:last]
        assert result[first:last] == pytest.approx(expected, abs=1e-5)


def test_a_drive_that_is_still_going_on_counts_like_one_that_was_cut_off():
    paid, worth = np.zeros(4, dtype=np.float32), np.array([0, 0, 0, 1], dtype=np.float32)
    values, _ = teach.followed(paid, worth, np.array([4]), np.array([0]), gamma=0.5, lam=1.0)
    assert values.tolist() == [0.125, 0.25, 0.5, 1.0]


def test_answers_beyond_the_limit_are_all_the_same():
    told, does = torch.tensor([[5.0, -4.0, 1.0, 5.0]]), torch.tensor([[3.5, -9.0, 0.5, 2.0]])
    assert teach.off(does, told).tolist() == [[0.0, 0.0, 0.25, 1.0]], "the app cuts them off at 3 anyway"


def test_a_taught_brain_is_saved_like_one_of_ml_agents(tmp_path):
    policy, critic = teach.networks(units=32)
    seen = torch.randn(200, teach.INPUTS) * 2 + 1
    teach.normalise(policy.actor, seen), teach.normalise(critic, seen)
    file = teach.save(policy, critic, tmp_path, "brain")
    actor, judge = teach.load(file)
    with torch.no_grad():
        assert torch.equal(teach.answer(actor, seen), teach.answer(policy.actor, seen)) and torch.equal(teach.value(judge, seen), teach.value(critic, seen))
        told = (teach.answer(actor, seen).clamp(-teach.LIMIT, teach.LIMIT) / teach.LIMIT).numpy()
    app = onnxruntime.InferenceSession(str(tmp_path / "brain.onnx"), providers=["CPUExecutionProvider"])
    assert app.run(["deterministic_continuous_actions"], {"obs_0": seen.numpy()})[0] == pytest.approx(told, abs=1e-4)
    body = actor.network_body.processors[0].normalizer
    assert body.running_mean == pytest.approx(seen.mean(0), abs=1e-5) and int(body.normalization_steps) == teach.FIRM
    assert (body.running_variance / body.normalization_steps).numpy() == pytest.approx(seen.var(0, unbiased=False).numpy(), rel=1e-3)
