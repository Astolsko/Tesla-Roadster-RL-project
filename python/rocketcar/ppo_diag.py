"""PPO that learns exactly as ML-Agents' own does, and also reports how the learning is going.

Registered as trainer type `ppo_diag`. Stock ML-Agents logs too little to tell a healthy run from a sick one: no KL, clip
fraction, explained variance or gradient norm, and only the absolute value of the policy loss.
`tests/test_ppo_diag.py` checks that both trainers end up with identical weights.
"""
import csv
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import attr
import numpy as np
from mlagents.torch_utils import torch
from mlagents.trainers.buffer import AgentBuffer, BufferKey, RewardSignalUtil
from mlagents.trainers.ppo.optimizer_torch import PPOSettings, TorchPPOOptimizer
from mlagents.trainers.ppo.trainer import PPOTrainer
from mlagents.trainers.settings import ScheduleType
from mlagents.trainers.torch_entities.action_log_probs import ActionLogProbs
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.trajectory import ObsUtil
from mlagents_envs.timers import timed

from . import paths


@attr.s(auto_attribs=True)
class DiagPPOSettings(PPOSettings):
    """The settings of `ppo`, with the same defaults: unless they are given, the schedules of beta and epsilon follow the
    learning rate's. ML-Agents applies that rule by trainer name, so it would silently leave this trainer out."""
    beta_schedule: Optional[ScheduleType] = None
    epsilon_schedule: Optional[ScheduleType] = None

    def __attrs_post_init__(self):
        self.beta_schedule = self.beta_schedule or self.learning_rate_schedule
        self.epsilon_schedule = self.epsilon_schedule or self.learning_rate_schedule


def predictions(buffer: AgentBuffer, reward_signals) -> Dict[str, torch.Tensor]:
    """What the critic expected from each step when it was played.

    ML-Agents 4.1.0 stores this under the same key as the returns (RewardSignalUtil.value_estimates_key), and the returns
    overwrite it. So its "old values" are the returns, and the clipping of the value loss never acts. The learning is left
    as it is; the real predictions are what is left of the returns without the advantages.
    """
    return {name: ModelUtils.list_to_tensor(buffer[RewardSignalUtil.returns_key(name)])
            - ModelUtils.list_to_tensor(buffer[RewardSignalUtil.advantage_key(name)]) for name in reward_signals}


def diagnostics(log_probs, old_log_probs, predicted, returns, masks, epsilon) -> Dict[str, float]:
    """How far one minibatch has moved the policy, and how good the value estimates were. Masked steps do not count.

    log_probs: one row per step and one column per action dimension. predicted and returns: one tensor per reward signal.
    """
    with torch.no_grad():
        keep = masks.flatten()
        per_dimension = (log_probs - old_log_probs)[keep]
        ratio = per_dimension.sum(dim=1)     # the policy's step is one 8-dimensional action, so its log-probs add up
        explained = []
        for name in returns:
            target, error = returns[name][keep], (returns[name] - predicted[name])[keep]
            variance = target.var(unbiased=False)
            explained.append(1.0 - (error.var(unbiased=False) / variance).item() if variance > 0 else float("nan"))
        return {
            "Diagnostics/Approx KL": ((ratio.exp() - 1.0) - ratio).mean().item(),
            # ML-Agents clips the ratio of each action dimension by itself, so that is what is counted.
            "Diagnostics/Clip Fraction": ((per_dimension.exp() - 1.0).abs() > epsilon).float().mean().item(),
            "Diagnostics/Explained Variance": float(np.mean(explained)),
        }


class DiagPPOOptimizer(TorchPPOOptimizer):
    @timed
    def update(self, batch: AgentBuffer, num_sequences: int) -> Dict[str, float]:
        """TorchPPOOptimizer.update from ML-Agents 4.1.0, line for line, with measurements added at the marked places.
        Copyright 2017 Unity Technologies, Apache License 2.0: see python/LICENSE-ML-AGENTS.txt."""
        decay_lr = self.decay_learning_rate.get_value(self.policy.get_current_step())
        decay_eps = self.decay_epsilon.get_value(self.policy.get_current_step())
        decay_bet = self.decay_beta.get_value(self.policy.get_current_step())
        returns = {}
        old_values = {}
        for name in self.reward_signals:
            old_values[name] = ModelUtils.list_to_tensor(batch[RewardSignalUtil.value_estimates_key(name)])
            returns[name] = ModelUtils.list_to_tensor(batch[RewardSignalUtil.returns_key(name)])

        n_obs = len(self.policy.behavior_spec.observation_specs)
        current_obs = [ModelUtils.list_to_tensor(obs) for obs in ObsUtil.from_buffer(batch, n_obs)]
        act_masks = ModelUtils.list_to_tensor(batch[BufferKey.ACTION_MASK])
        actions = AgentAction.from_buffer(batch)

        memories = [ModelUtils.list_to_tensor(batch[BufferKey.MEMORY][i])
                    for i in range(0, len(batch[BufferKey.MEMORY]), self.policy.sequence_length)]
        if len(memories) > 0:
            memories = torch.stack(memories).unsqueeze(0)
        value_memories = [ModelUtils.list_to_tensor(batch[BufferKey.CRITIC_MEMORY][i])
                          for i in range(0, len(batch[BufferKey.CRITIC_MEMORY]), self.policy.sequence_length)]
        if len(value_memories) > 0:
            value_memories = torch.stack(value_memories).unsqueeze(0)

        run_out = self.policy.actor.get_stats(
            current_obs, actions, masks=act_masks, memories=memories, sequence_length=self.policy.sequence_length)
        log_probs = run_out["log_probs"]
        entropy = run_out["entropy"]
        values, _ = self.critic.critic_pass(current_obs, memories=value_memories, sequence_length=self.policy.sequence_length)
        old_log_probs = ActionLogProbs.from_buffer(batch).flatten()
        log_probs = log_probs.flatten()
        loss_masks = ModelUtils.list_to_tensor(batch[BufferKey.MASKS], dtype=torch.bool)
        value_loss = ModelUtils.trust_region_value_loss(values, old_values, returns, decay_eps, loss_masks)
        policy_loss = ModelUtils.trust_region_policy_loss(
            ModelUtils.list_to_tensor(batch[BufferKey.ADVANTAGES]), log_probs, old_log_probs, loss_masks, decay_eps)
        loss = policy_loss + 0.5 * value_loss - decay_bet * ModelUtils.masked_mean(entropy, loss_masks)

        ModelUtils.update_learning_rate(self.optimizer, decay_lr)
        self.optimizer.zero_grad()
        loss.backward()

        # Added: measured before the step, nothing is clipped or changed.
        with torch.no_grad():
            gradients = [p.grad for group in self.optimizer.param_groups for p in group["params"] if p.grad is not None]
            grad_norm = torch.sqrt(sum(g.pow(2).sum() for g in gradients)).item()

        self.optimizer.step()
        return {
            "Losses/Policy Loss": torch.abs(policy_loss).item(),    # absolute, as in stock ML-Agents
            "Losses/Value Loss": value_loss.item(),
            "Policy/Learning Rate": decay_lr,
            "Policy/Epsilon": decay_eps,
            "Policy/Beta": decay_bet,
            # Added
            "Losses/Policy Loss Signed": policy_loss.item(),
            "Losses/Total Loss": loss.item(),
            "Diagnostics/Grad Norm": grad_norm,
            **diagnostics(log_probs, old_log_probs, predictions(batch, self.reward_signals), returns, loss_masks, decay_eps),
        }


def open_table(path: Path, columns) -> Tuple[Any, Any]:
    """A CSV file that is on disk after every row, and goes on where it stopped when a run is resumed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("a", newline="", buffering=1)
    rows = csv.writer(file)
    if path.stat().st_size == 0:
        rows.writerow(columns)
    return file, rows


class ValueCalibration:
    """Compares what the critic predicted with what then really happened, for a random share of the steps of finished episodes.

    The trainer sees long episodes in pieces, so the pieces are joined again first. Episodes that ran out of time are left
    out: their rewards were cut off, and the critic rightly expects more.
    """
    SHARE = 1 / 200     # a run of three hours then fills about 15 MB

    def __init__(self, path: Path, gamma: float, share: float = SHARE):
        self.gamma, self.share = gamma, share
        self.pieces: Dict[str, list] = defaultdict(list)
        self.dice = random.Random(0)     # its own, so that measuring does not change the training
        self.file, self.rows = open_table(path, ["step", "decisions_to_end", "predicted", "actual"])

    def add(self, agent: str, values, rewards, done: bool, interrupted: bool, step: int) -> None:
        self.pieces[agent] += zip(map(float, values), map(float, rewards))
        if not done:
            return
        episode = self.pieces.pop(agent)
        if interrupted:
            return
        actual, returns = 0.0, []
        for _, reward in reversed(episode):
            actual = reward + self.gamma * actual
            returns.append(actual)
        for i, (predicted, _) in enumerate(episode):
            if self.dice.random() < self.share:
                to_end = len(episode) - 1 - i
                self.rows.writerow([step, to_end, round(predicted, 5), round(returns[to_end], 5)])


class DiagPPOTrainer(PPOTrainer):
    def __init__(self, behavior_name, reward_buff_cap, trainer_settings, training, load, seed, artifact_path):
        super().__init__(behavior_name, reward_buff_cap, trainer_settings, training, load, seed, artifact_path)
        gamma = next(iter(trainer_settings.reward_signals.values())).gamma
        folder = paths.log_folder(artifact_path)
        self.calibration = ValueCalibration(folder / "value_calibration.csv", gamma)
        self.updates_file, self.updates = open_table(folder / "updates.csv", ["step", "time", "seconds"])

    def create_optimizer(self) -> TorchPPOOptimizer:
        return DiagPPOOptimizer(self.policy, self.trainer_settings)

    def add_policy(self, parsed_behavior_id, policy) -> None:
        super().add_policy(parsed_behavior_id, policy)
        if self.get_step == 0:
            # The brain before any training, to compare everything later with. Exporting a model draws random numbers;
            # putting the generator back leaves the training exactly as it would have been.
            state = torch.get_rng_state()
            self.model_saver.save_checkpoint(self.brain_name, 0)
            torch.set_rng_state(state)

    def _process_trajectory(self, trajectory) -> None:
        before = self.update_buffer.num_experiences
        super()._process_trajectory(trajectory)
        added = self.update_buffer.num_experiences - before
        if added > 0:
            name = next(iter(self.optimizer.reward_signals))
            newest = {key: self.update_buffer[key][-added:] for key in (RewardSignalUtil.returns_key(name), RewardSignalUtil.advantage_key(name))}
            values = predictions(newest, [name])[name].tolist()
            self.calibration.add(trajectory.agent_id, values, (s.reward for s in trajectory.steps),
                                 trajectory.done_reached, trajectory.interrupted, self.get_step)

    def _update_policy(self) -> bool:
        started = time.time()
        updated = super()._update_policy()
        self.updates.writerow([self.get_step, round(time.time(), 3), round(time.time() - started, 3)])
        return updated

    @staticmethod
    def get_trainer_name() -> str:
        return "ppo_diag"


def get_type_and_setting() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    name = DiagPPOTrainer.get_trainer_name()
    return {name: DiagPPOTrainer}, {name: DiagPPOSettings}
