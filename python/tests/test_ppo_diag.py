"""The trainer plugin must learn exactly like ML-Agents' own PPO, and its measurements must be right."""
import csv
import math

import attr
import numpy as np
import pandas as pd
import pytest
from mlagents.plugins.trainer_type import register_trainer_plugins
from mlagents.torch_utils import torch
from mlagents.trainers.behavior_id_utils import BehaviorIdentifiers
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.settings import RunOptions
from mlagents.trainers.stats import StatsAggregationMethod, StatsReporter, StatsSummary
from mlagents.trainers.torch_entities.action_log_probs import LogProbsTuple
from mlagents.trainers.trajectory import AgentExperience, Trajectory
from mlagents_envs.base_env import ActionSpec, ActionTuple, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType

from rocketcar.csv_stats import CsvWriter
from rocketcar import quick
from rocketcar.ppo_diag import DiagPPOTrainer, ValueCalibration, diagnostics, predictions

OBS, ACTIONS, BEHAVIOR = 89, 8, "RocketCar?team=0"
SPEC = BehaviorSpec([ObservationSpec((OBS,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "obs")], ActionSpec.create_continuous(ACTIONS))


def settings(trainer_type, **hyperparameters):
    register_trainer_plugins()
    return RunOptions.from_dict({"behaviors": {"RocketCar": {
        "trainer_type": trainer_type,
        "hyperparameters": {"batch_size": 128, "buffer_size": 1024, "learning_rate": 1e-3, "num_epoch": 3, **hyperparameters},
        "network_settings": {"normalize": True, "hidden_units": 64, "num_layers": 3},
        "reward_signals": {"extrinsic": {"gamma": 0.995, "strength": 1.0}},
        "time_horizon": 64, "max_steps": 100000, "summary_freq": 1000,
    }}}).behaviors["RocketCar"]


def rollout(trainer, dice, length, agent):
    """One piece of an episode, with actions drawn from the trainer's current policy."""
    obs = dice.normal(size=(length + 1, OBS)).astype(np.float32)
    with torch.no_grad():
        action, out, _ = trainer.policy.actor.get_action_and_stats([torch.as_tensor(obs[:length])])
        env_action, log_probs = action.to_action_tuple(), out["log_probs"].to_log_probs_tuple()
    ends = dice.random() < 0.5
    steps = [AgentExperience(
        obs=[obs[i]], reward=float(dice.normal(0.1, 0.3)), done=ends and i == length - 1,
        action=ActionTuple(continuous=env_action.continuous[i], discrete=np.zeros(0, np.int32)),
        action_probs=LogProbsTuple(continuous=log_probs.continuous[i], discrete=np.zeros(0, np.float32)),
        action_mask=None, prev_action=np.zeros(ACTIONS, np.float32), interrupted=bool(ends and dice.random() < 0.3), memory=None,
        group_status=[], group_reward=0.0) for i in range(length)]
    return Trajectory(steps=steps, next_obs=[obs[length]], next_group_obs=[], agent_id=agent, behavior_id=BEHAVIOR)


def train(trainer_class, trainer_type, folder, updates=3):
    np.random.seed(7)
    torch.manual_seed(7)
    dice = np.random.default_rng(7)
    trainer = trainer_class("RocketCar", 20, settings(trainer_type), True, False, 7, str(folder / "RocketCar"))
    ids = BehaviorIdentifiers.from_name_behavior_id(BEHAVIOR)
    trainer.add_policy(ids, trainer.create_policy(ids, SPEC))
    start = weights(trainer)
    piece = 0
    for _ in range(updates):
        while not trainer._is_ready_update():
            trainer._process_trajectory(rollout(trainer, dice, 64, f"agent {piece % 5}"))
            piece += 1
        trainer._update_policy()
    return trainer, start, weights(trainer)


def weights(trainer):
    return {f"{part} {name}": value.clone() for part, module in (("actor", trainer.policy.actor), ("critic", trainer.optimizer.critic))
            for name, value in module.state_dict().items()}


def test_learns_exactly_like_stock_ppo(tmp_path):
    quick.uninstall()
    _, start, stock = train(PPOTrainer, "ppo", tmp_path / "stock")
    quick.install()          # as in a real training
    _, start_diag, diag = train(DiagPPOTrainer, "ppo_diag", tmp_path / "diag")
    quick.uninstall()
    assert stock.keys() == diag.keys() and len(stock) > 15
    assert all(torch.equal(start[k], start_diag[k]) for k in start)
    assert all(torch.equal(stock[k], diag[k]) for k in stock), "weights differ"
    moved = [k for k in stock if "weight" in k and not torch.equal(stock[k], start[k])]
    assert len(moved) >= 8, "nothing was learnt, so the comparison proves nothing"


def test_settings_have_the_defaults_of_stock_ppo():
    """ML-Agents makes the other schedules follow the learning rate's, but only for trainers called ppo or poca."""
    for given in ({}, {"learning_rate_schedule": "constant"}, {"learning_rate_schedule": "constant", "beta_schedule": "linear"}):
        stock, diag = settings("ppo", **given).hyperparameters, settings("ppo_diag", **given).hyperparameters
        assert attr.asdict(stock) == attr.asdict(diag)


def test_every_statistic_of_the_spec_is_reported(tmp_path):
    StatsReporter.stats_dict.clear()
    train(DiagPPOTrainer, "ppo_diag", tmp_path, updates=1)
    reported = StatsReporter.stats_dict["RocketCar"]
    for name in ("Diagnostics/Approx KL", "Diagnostics/Clip Fraction", "Diagnostics/Explained Variance", "Diagnostics/Grad Norm",
                 "Losses/Policy Loss Signed", "Losses/Total Loss", "Losses/Policy Loss", "Losses/Value Loss", "Policy/Learning Rate"):
        assert len(reported[name]) == 1 and math.isfinite(reported[name][0]), name
    assert (tmp_path / "RocketCar" / "RocketCar-0.onnx").exists(), "the untrained brain is saved for comparison"


def test_predictions_are_what_the_critic_really_said(tmp_path):
    """ML-Agents overwrites them with the returns, which would make every critic look perfect."""
    np.random.seed(3)
    torch.manual_seed(3)
    dice = np.random.default_rng(3)
    trainer = DiagPPOTrainer("RocketCar", 20, settings("ppo_diag"), True, False, 3, str(tmp_path / "RocketCar"))
    ids = BehaviorIdentifiers.from_name_behavior_id(BEHAVIOR)
    trainer.add_policy(ids, trainer.create_policy(ids, SPEC))
    said, ask = [], trainer.optimizer.get_trajectory_value_estimates

    def listen(*args, **kwargs):
        answer = ask(*args, **kwargs)
        said.extend(answer[0]["extrinsic"])
        return answer

    trainer.optimizer.get_trajectory_value_estimates = listen
    while not trainer._is_ready_update():
        trainer._process_trajectory(rollout(trainer, dice, 64, "agent"))
    recovered = predictions(trainer.update_buffer, trainer.optimizer.reward_signals)["extrinsic"].numpy()
    np.testing.assert_allclose(recovered, said, atol=1e-5)

    StatsReporter.stats_dict.clear()
    trainer._update_policy()
    explained = StatsReporter.stats_dict["RocketCar"]["Diagnostics/Explained Variance"][0]
    assert -5 < explained < 0.5, "an untrained critic cannot explain random rewards"


# ---- the measurements

def measure(shift, values=None, returns=None, masks=None, n=1000, epsilon=0.2):
    old = torch.randn(n, ACTIONS)
    returns = torch.randn(n) if returns is None else returns
    values = returns.clone() if values is None else values
    masks = torch.ones(n, dtype=torch.bool) if masks is None else masks
    return diagnostics(old + shift, old, {"r": values}, {"r": returns}, masks, epsilon)


def test_an_unchanged_policy_measures_zero():
    d = measure(0.0)
    assert d["Diagnostics/Approx KL"] == 0.0 and d["Diagnostics/Clip Fraction"] == 0.0
    assert d["Diagnostics/Explained Variance"] == 1.0


def test_log_probs_are_summed_for_kl_and_kept_apart_for_clipping():
    shift = torch.zeros(1000, ACTIONS)
    shift[:, :2] = 0.25                  # e^0.25 = 1.28: two of eight dimensions are outside 1 +/- 0.2
    d = measure(shift)
    assert d["Diagnostics/Approx KL"] == pytest.approx(math.exp(0.5) - 1 - 0.5, rel=1e-3)
    assert d["Diagnostics/Clip Fraction"] == pytest.approx(2 / 8)
    assert measure(torch.full((1000, ACTIONS), 0.17))["Diagnostics/Clip Fraction"] == 0.0


def test_kl_agrees_with_the_exact_one_between_gaussians():
    torch.manual_seed(1)
    old = torch.distributions.Normal(torch.zeros(ACTIONS), 1.0)
    new = torch.distributions.Normal(torch.full((ACTIONS,), 0.05), 0.98)
    actions = old.sample((400000,))
    zeros = torch.randn(len(actions))
    d = diagnostics(new.log_prob(actions), old.log_prob(actions), {"r": zeros}, {"r": zeros}, torch.ones(len(actions), dtype=torch.bool), 0.2)
    exact = torch.distributions.kl_divergence(old, new).sum().item()
    assert d["Diagnostics/Approx KL"] == pytest.approx(exact, rel=0.05)


def test_explained_variance():
    returns = torch.randn(1000)
    assert measure(0.0, values=torch.full((1000,), 3.0), returns=returns)["Diagnostics/Explained Variance"] == pytest.approx(0.0, abs=1e-5)
    assert measure(0.0, values=-returns, returns=returns)["Diagnostics/Explained Variance"] == pytest.approx(-3.0, abs=1e-4)
    assert math.isnan(measure(0.0, returns=torch.ones(1000))["Diagnostics/Explained Variance"]), "constant returns have nothing to explain"


def test_masked_steps_do_not_count():
    shift, returns, masks = torch.zeros(1000, ACTIONS), torch.randn(1000), torch.ones(1000, dtype=torch.bool)
    values = returns.clone()
    shift[500:], values[500:], masks[500:] = 5.0, -40.0, False
    assert measure(shift, values, returns, masks) == measure(0.0)


# ---- files

def test_value_calibration_joins_the_pieces_of_an_episode(tmp_path):
    path = tmp_path / "v.csv"
    calibration = ValueCalibration(path, gamma=0.5, share=1.0)
    calibration.add("a", [1, 2], [0, 0], False, False, 10)
    calibration.add("b", [9, 9], [1, 1], True, True, 11)          # ran out of time: left out
    calibration.add("a", [3, 4], [0, 8], True, False, 12)
    calibration.add("a", [5], [1], True, False, 13)               # the same car's next episode
    rows = list(csv.DictReader(path.open()))
    assert {(float(r["predicted"]), float(r["actual"])) for r in rows} == {(1, 1), (2, 2), (3, 4), (4, 8), (5, 1)}
    assert {r["step"] for r in rows} == {"12", "13"}


def test_csv_keeps_spread_and_count_and_can_be_continued(tmp_path):
    path = tmp_path / "s.csv"
    reward = StatsSummary([1.0, 2.0, 6.0], StatsAggregationMethod.HISTOGRAM)
    CsvWriter(path, resume=False).write_stats("RocketCar", {"Environment/Cumulative Reward": reward, "Step": reward}, 100)
    CsvWriter(path, resume=True).write_stats("RocketCar", {"Task/Success": StatsSummary([1.0], StatsAggregationMethod.AVERAGE)}, 200)
    rows = list(csv.DictReader(path.open()))
    assert [(r["step"], r["stat"], r["mean"], r["count"], r["min"], r["max"]) for r in rows] == [
        ("100", "Environment/Cumulative Reward", "3", "3", "1", "6"), ("200", "Task/Success", "1", "1", "1", "1")]
    assert float(rows[0]["std"]) == pytest.approx(np.std([1, 2, 6]), rel=1e-6)


def test_value_calibration_takes_a_fair_and_small_share(tmp_path):
    path = tmp_path / "calibration.csv"
    calibration = ValueCalibration(path, gamma=1.0)
    for car in range(400):
        calibration.add(str(car), [0.0] * 500, [1.0] * 500, True, False, car)
    calibration.file.flush()
    rows = pd.read_csv(path)
    assert 800 < len(rows) < 1200                                  # 1 in 200 of 200,000
    assert (rows["actual"] == rows["decisions_to_end"] + 1).all()   # the return belongs to the same step
    assert 220 < rows["decisions_to_end"].mean() < 280              # early and late steps alike
