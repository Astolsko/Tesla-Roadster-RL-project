"""Teaches one brain what the brains of the single levels can do, each on its own level.

    python -m rocketcar.teach Taught_s1 --teachers Drive=Drive_s1 Wall=Wall_s1 ...

Every new level wipes out most of what a brain could do before (see the graph retention_matrix). So here no level is left behind: in every round cars drive on all
of them, and in each situation they get into, the brain that passed that level says what it would do there and what it thinks the situation
is worth. The pupil practises everything collected so far. In the first round the teachers drive, from then on the pupil itself, so that it
learns to get out of the situations that its own mistakes lead to, which its teachers never see. Difficulty, practice starts and randomness
vary as in training. This is DAgger (Ross et al. 2011) with several teachers, also called policy distillation (Rusu et al. 2015).

At the end the pupil drives on all these levels and on the course, and its critic learns what really followed from every situation. Its teachers never saw the
course, and on the small levels a reward counted half after eight seconds; on the course, where a drive takes much longer, it has to count for longer (GAMMA).
Without this the first updates of PPO would act on wrong judgements and spoil what has just been taught.

The result is saved like a run, so that PPO can go on from it: make train CONFIG=configs/Course.yaml RUN=<id> PARENT=Taught_s1
"""
import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import meta, paths
from .data import COURSE
from .evaluate import CHECKPOINT_SEED, Job, run_jobs, start_app, summarise
from .paths import BEHAVIOR, Run

INPUTS, OUTPUTS, UNITS, LAYERS = 89, 8, 256, 3
LIMIT = 3.0                     # ML-Agents cuts a brain's answers off here, and the app sees them divided by it
CARS, DECISIONS = 100, 300      # for each drive
JOURNEY = 500                   # decisions for which a drive is followed at the end
GAMMA, LAMBDA = 0.998, 0.95     # as in configs/Course.yaml
FIRM = 20_000_000               # situations for which the averages count that the inputs are scaled by: PPO goes on averaging, and must not shift them fast
SEED = 1_800_000_000            # of the starts; a range that neither training nor any test uses
BATCH = 8192


@dataclass(frozen=True)
class Drive:
    app: str
    level: str
    teacher: str                # checkpoint of the brain that passed the level
    driver: str                 # checkpoint of the one that steers
    difficulty: float
    practice: float
    seed: int
    out: str
    cars: int = CARS
    decisions: int = DECISIONS


# ---- brains

def networks(units: int = UNITS, layers: int = LAYERS):
    """A new driver and a new critic, exactly as ML-Agents builds them."""
    from mlagents.trainers.policy.torch_policy import TorchPolicy
    from mlagents.trainers.settings import NetworkSettings
    from mlagents.trainers.torch_entities.networks import SimpleActor, ValueNetwork
    from mlagents_envs.base_env import ActionSpec, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType
    seen = ObservationSpec((INPUTS,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "obs_0")
    settings = NetworkSettings(normalize=True, hidden_units=units, num_layers=layers)
    policy = TorchPolicy(0, BehaviorSpec([seen], ActionSpec.create_continuous(OUTPUTS)), settings, SimpleActor, {"conditional_sigma": False, "tanh_squash": False})
    return policy, ValueNetwork(["extrinsic"], [seen], settings)


def load(checkpoint: str | Path):
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    units, layers = saved["Policy"]["network_body._body_endoder.seq_layers.0.weight"].shape[0], sum("seq_layers" in n and n.endswith("weight") for n in saved["Policy"])
    policy, critic = networks(units, layers)
    policy.actor.load_state_dict(saved["Policy"])
    critic.load_state_dict(saved["Optimizer:critic"])
    return policy.actor.eval(), critic.eval()


def answer(actor, seen):
    """What a brain would do, without its randomness and before anything is cut off."""
    return actor.action_model._continuous_distribution.mu(actor.network_body([seen])[0])


def spread(actor):
    return actor.action_model._continuous_distribution.log_sigma.exp()


def value(critic, seen):
    return critic.critic_pass([seen])[0]["extrinsic"]


def save(policy, critic, folder: Path, name: str) -> Path:
    """As ML-Agents saves a brain: a checkpoint to go on from, and an .onnx file to drive with."""
    import torch
    from mlagents.trainers.torch_entities.model_serialization import ModelSerializer
    folder.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam([*policy.actor.parameters(), *critic.parameters()], lr=3e-4)       # one that has not learnt anything yet
    state = {"Policy": policy.actor.state_dict(), "global_step": policy.global_step.state_dict(), "Optimizer:value_optimizer": optimizer.state_dict(), "Optimizer:critic": critic.state_dict()}
    torch.save(state, folder / f"{name}.pt")
    torch.save(state, folder / "checkpoint.pt")
    ModelSerializer(policy).export_policy_model(str(folder / name))
    return folder / f"{name}.pt"


# ---- driving

def drive(job: Drive) -> str:
    """Lets a crowd drive for a while and asks the teacher about every situation."""
    import torch
    from mlagents_envs.base_env import ActionTuple
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    from . import quick
    quick.install()
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    torch.set_num_threads(1)
    (teacher, critic), (driver, _) = load(job.teacher), load(job.driver)
    dice = torch.Generator().manual_seed(job.seed)
    calm = torch.rand(job.cars, 1, generator=dice)          # every car has its own share of the randomness of training, some hardly any, as in a test
    engine = EngineConfigurationChannel()
    situations, told, worth = [], [], []
    with tempfile.TemporaryDirectory(prefix="rocketcar_teach_") as scratch:
        env = start_app(file_name=job.app, no_graphics=True, side_channels=[engine, StatsSideChannel()], timeout_wait=60, log_folder=scratch,
                        additional_args=[str(a) for a in ("--level", job.level, "--cars", job.cars, "--difficulty", job.difficulty, "--env-seed", job.seed, "--practice", job.practice)])
        try:
            engine.set_configuration_parameters(time_scale=20.0, capture_frame_rate=60)
            env.reset()
            behavior = next(iter(env.behavior_specs))
            for _ in range(job.decisions):
                waiting, _ = env.get_steps(behavior)
                if len(waiting):
                    seen = torch.as_tensor(waiting.obs[0])
                    with torch.no_grad():
                        situations.append(waiting.obs[0].copy())
                        told.append(answer(teacher, seen).numpy())
                        worth.append(value(critic, seen).numpy().ravel())
                        does = answer(driver, seen) + torch.randn(len(seen), OUTPUTS, generator=dice) * spread(driver) * calm[waiting.agent_id % job.cars]     # ids count the episodes, not the cars
                    env.set_actions(behavior, ActionTuple(continuous=(does.clamp(-LIMIT, LIMIT) / LIMIT).numpy()))
                env.step()
        finally:
            env.close()
    np.savez(job.out, seen=np.concatenate(situations), told=np.concatenate(told).astype(np.float32), worth=np.concatenate(worth).astype(np.float32))
    return job.out


def follow(job: Drive) -> str:
    """Lets a crowd drive on, as random as in training, and writes down for every situation the reward until the next one and whether the drive went on."""
    import torch
    from mlagents_envs.base_env import ActionTuple
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

    from . import quick
    quick.install()
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    torch.set_num_threads(1)
    driver, _ = load(job.driver)
    dice = torch.Generator().manual_seed(job.seed)
    engine = EngineConfigurationChannel()
    seen, drives, latest = [], [], {}       # drives: lists of [situation, reward since the one before]; latest: the one that each car is on
    count = 0
    with tempfile.TemporaryDirectory(prefix="rocketcar_follow_") as scratch:
        env = start_app(file_name=job.app, no_graphics=True, side_channels=[engine, StatsSideChannel()], timeout_wait=60, log_folder=scratch,
                        additional_args=[str(a) for a in ("--level", job.level, "--cars", job.cars, "--difficulty", job.difficulty, "--env-seed", job.seed, "--practice", job.practice)])
        try:
            engine.set_configuration_parameters(time_scale=20.0, capture_frame_rate=60)
            env.reset()
            behavior = next(iter(env.behavior_specs))
            for _ in range(job.decisions):
                waiting, ended = env.get_steps(behavior)
                for part, over in ((ended, True), (waiting, False)):
                    if len(part) == 0:
                        continue
                    seen.append(part.obs[0].copy())
                    for i, (car, reward) in enumerate(zip(part.agent_id, part.reward)):
                        if over and car not in latest:
                            continue
                        drive = latest.setdefault(car, {"at": [], "paid": [], "over": 0})
                        drive["at"].append(count + i), drive["paid"].append(reward)
                        if over:
                            drive["over"] = 1 if part.interrupted[i] else 2       # 1: only cut off, so what it would have earned afterwards counts
                            drives.append(latest.pop(car))
                    count += len(part)
                if len(waiting):
                    with torch.no_grad():
                        now = torch.as_tensor(waiting.obs[0])
                        does = answer(driver, now) + torch.randn(len(now), OUTPUTS, generator=dice) * spread(driver)
                    env.set_actions(behavior, ActionTuple(continuous=(does.clamp(-LIMIT, LIMIT) / LIMIT).numpy()))
                env.step()
        finally:
            env.close()
    drives = [d for d in [*drives, *latest.values()] if len(d["at"]) > 1]
    np.savez(job.out, seen=np.concatenate(seen), at=np.concatenate([d["at"] for d in drives]), paid=np.concatenate([d["paid"] for d in drives]).astype(np.float32),
             length=np.array([len(d["at"]) for d in drives]), over=np.array([d["over"] for d in drives]))
    return job.out


# ---- learning

def off(does, told):
    """How far the pupil is from its teacher. Beyond the limit all answers do the same, so there it does not matter how far beyond they are."""
    aim = told.clamp(-LIMIT, LIMIT)
    same = ((told >= LIMIT) & (does >= LIMIT)) | ((told <= -LIMIT) & (does <= -LIMIT))
    return ((does - aim) ** 2).masked_fill(same, 0.0)


class Lessons:
    """Everything collected so far, in memory."""

    def __init__(self):
        self.seen, self.told, self.worth, self.level = [], [], [], []

    def add(self, file: str, level: int) -> None:
        with np.load(file) as data:
            self.seen.append(data["seen"]), self.told.append(data["told"]), self.worth.append(data["worth"])
        self.level.append(np.full(len(self.worth[-1]), level, dtype=np.int64))

    def all(self):
        import torch
        return tuple(torch.from_numpy(np.concatenate(part)) for part in (self.seen, self.told, self.worth, self.level))


def normalise(network, seen) -> None:
    """Gives the network the mean and spread of what it will see. ML-Agents keeps the variance as a sum."""
    import torch
    normalizer = network.network_body.processors[0].normalizer
    normalizer.normalization_steps = torch.tensor(FIRM)
    normalizer.running_mean = seen.mean(0)
    normalizer.running_variance = (seen.var(0, unbiased=False) + 1e-6) * FIRM


def practise(policy, critic, lessons: Lessons, steps: int, fastest: float, slowest: float, seed: int) -> dict:
    """Goes through the lessons in random order, slower and slower. Returns how far off it still is on each level (the mean of the last tenth)."""
    import torch
    seen, told, worth, level = lessons.all()
    dice = torch.Generator().manual_seed(seed)
    parameters = [p for p in [*policy.actor.parameters(), *critic.parameters()] if p.requires_grad and p is not policy.actor.action_model._continuous_distribution.log_sigma]
    adam = torch.optim.Adam(parameters, lr=fastest)
    policy.actor.train(), critic.train()
    order, at, late = torch.randperm(len(seen), generator=dice), 0, []
    for step in range(steps):
        for group in adam.param_groups:
            group["lr"] = slowest + 0.5 * (fastest - slowest) * (1 + np.cos(np.pi * step / steps))
        if at + BATCH > len(order):
            order, at = torch.randperm(len(seen), generator=dice), 0
        pick, at = order[at:at + BATCH], at + BATCH
        x = seen[pick]
        driving, judging = off(answer(policy.actor, x), told[pick]).mean(1), (value(critic, x).ravel() - worth[pick]) ** 2
        adam.zero_grad()
        (driving.mean() + judging.mean()).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        adam.step()
        if step >= int(0.9 * steps):
            late.append((level[pick], driving.detach(), judging.detach()))
    policy.actor.eval(), critic.eval()
    levels, driving, judging = (torch.cat(part) for part in zip(*late))
    return {int(i): (float(driving[levels == i].mean().sqrt()), float(judging[levels == i].mean().sqrt())) for i in levels.unique()}


def followed(paid: np.ndarray, worth: np.ndarray, length: np.ndarray, over: np.ndarray, gamma: float = GAMMA, lam: float = LAMBDA) -> tuple[np.ndarray, np.ndarray]:
    """What every situation was worth, seen from the end of its drive, as PPO reckons it: the rewards that followed, and beyond some seconds more and more what the
    critic expects. All drives lie one behind the other. The last situation of each has nothing after it: returned are the values and which of them count."""
    result, counts = np.zeros(len(paid), dtype=np.float32), np.ones(len(paid), dtype=bool)
    end = np.cumsum(length)
    for first, last, how in zip(end - length, end - 1, over):
        counts[last] = False
        after = 0.0 if how == 2 else float(worth[last])         # an accident or success ends everything. Whoever was only cut off would have gone on
        result[last] = after
        for i in range(last - 1, first - 1, -1):
            expected = float(worth[i + 1]) if i + 1 < last or how != 2 else 0.0
            after = float(paid[i + 1]) + gamma * ((1 - lam) * expected + lam * after)
            result[i] = after
    return result, counts


def appraise(critic, journeys: list[str], levels: list[str], sweeps: int, steps: int, seed: int, fastest: float = 5e-4, slowest: float = 5e-5) -> dict:
    """Teaches the critic what really followed. Every sweep reckons it anew with what the critic has learnt by then, because a drive lasts longer than it was watched.
    Returns for each level how much of the differences between situations it explains."""
    import torch
    parts = {name: [] for name in ("seen", "paid", "length", "over", "level")}
    for number, file in enumerate(journeys):
        with np.load(file) as data:
            parts["seen"].append(data["seen"][data["at"]])
            for name in ("paid", "length", "over"):
                parts[name].append(data[name])
            parts["level"].append(np.full(len(data["at"]), number // 2))
    seen, (paid, length, over, level) = torch.from_numpy(np.concatenate(parts["seen"])), (np.concatenate(parts[n]) for n in ("paid", "length", "over", "level"))
    dice = torch.Generator().manual_seed(seed)
    adam = torch.optim.Adam(critic.parameters(), lr=fastest)

    def expects() -> np.ndarray:
        with torch.no_grad():
            return torch.cat([value(critic, part).ravel() for part in seen.split(65536)]).numpy()
    for sweep in range(sweeps):
        what, counts = followed(paid, expects(), length, over)
        aim, use = torch.from_numpy(what), torch.from_numpy(np.flatnonzero(counts))
        critic.train()
        for step in range(steps):
            for group in adam.param_groups:
                group["lr"] = slowest + 0.5 * (fastest - slowest) * (1 + np.cos(np.pi * (sweep * steps + step) / (sweeps * steps)))
            pick = use[torch.randint(len(use), (BATCH,), generator=dice)]
            loss = ((value(critic, seen[pick]).ravel() - aim[pick]) ** 2).mean()
            adam.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            adam.step()
        critic.eval()
    now = expects()
    what, counts = followed(paid, now, length, over)
    return {name: round(float(1 - np.var((what - now)[here]) / np.var(what[here])), 3) for i, name in enumerate(levels) if (here := counts & (level == i)).any()}


def exam(app: Path, brain: Path, levels: list[str], episodes: int, workers: int, seed: int = CHECKPOINT_SEED) -> pd.DataFrame:
    """Held-out success on the hardest difficulty of every level, without randomness."""
    with tempfile.TemporaryDirectory(prefix="rocketcar_exam_") as scratch:
        jobs = [Job(str(app), str(brain), level, "hard", seed + 2, episodes, f"{scratch}/{level}.csv", step=i) for i, level in enumerate(levels)]
        rates = summarise(run_jobs(jobs, workers)).set_index("step").loc[range(len(levels))].reset_index(drop=True)
    return rates.assign(level=levels)[["level", "episodes", "successes", "rate", "low", "high"]]


def teach(run: Run, teachers: dict[str, str], rounds: int, steps: int, workers: int, units: int, seed: int = 1, threads: int = 4, sweeps: int = 8, exams: int = 3, cars: int = CARS, decisions: int = DECISIONS,
          journey: int = JOURNEY, exam_episodes: int = 100) -> None:
    import torch
    if run.meta.exists():
        raise FileExistsError(f"{run.folder} already holds a run. Choose a new run id")
    for level, teacher in teachers.items():
        Run(teacher).check_fit()
        if json.loads(Run(teacher).meta.read_text())["level"] != level:
            raise ValueError(f"{teacher} is not a brain of {level}")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    app, levels = meta.keep_app(), list(teachers)
    for folder in (run.data, run.plots, run.models, run.checkpoints):
        folder.mkdir(parents=True, exist_ok=True)
    record = {"run_id": run.id, "level": "All", "levels": levels, "seed": seed, "purpose": "one brain that is taught by the brains of the single levels", "teachers": teachers, "parent_run": None, "started": meta.now(),
              "started_unix": time.time(), **meta.code(), "app": str(app), "app_id": app.parent.name, "controls": paths.CONTROLS, "senses": paths.SENSES.get("All", 1), "ended": None, "minutes": None, "final_step": None,
              "rounds": rounds, "steps_per_round": steps, "hidden_units": units, "gamma": GAMMA, "versions": meta.versions(), "machine": meta.machine()}
    run.meta.write_text(json.dumps(record, indent=2) + "\n")
    checkpoints = {level: str(Run(teacher).checkpoints / BEHAVIOR / "checkpoint.pt") for level, teacher in teachers.items()}
    policy, critic = networks(units)
    with torch.no_grad():       # as random as its teachers are on average
        policy.actor.action_model._continuous_distribution.log_sigma[:] = torch.stack([spread(load(c)[0]).log() for c in checkpoints.values()]).mean(0)

    lessons, pupil, history, brains, dice = Lessons(), None, [], [], np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(prefix="rocketcar_lessons_") as scratch, ProcessPoolExecutor(workers) as pool:
        for number in range(rounds):
            jobs = [Drive(str(app), level, checkpoints[level], str(pupil or checkpoints[level]), difficulty, practice, SEED + 1000 * seed + 100 * number + 2 * i + half, f"{scratch}/{number}_{level}_{half}.npz", cars, decisions)
                    for i, level in enumerate(levels) for half, (difficulty, practice) in enumerate(((1.0, 0.3), (round(float(dice.uniform()), 2), 0.7)))]
            for job, file in zip(jobs, pool.map(drive, jobs)):
                lessons.add(file, levels.index(job.level))
                os.remove(file)
            if number == 0:
                seen = lessons.all()[0]
                normalise(policy.actor, seen), normalise(critic, seen)
            last = number == rounds - 1
            distance = practise(policy, critic, lessons, steps * (3 if last else 1), 1e-3 if number < rounds / 2 else 5e-4, 2e-5 if last else 1e-4, seed + number)
            situations = sum(map(len, lessons.worth))
            pupil = save(policy, critic, run.checkpoints / BEHAVIOR, f"{BEHAVIOR}-{situations}")
            brain = run.models / f"{BEHAVIOR}-{situations}.onnx"
            pupil.with_suffix(".onnx").replace(brain)
            minutes = (time.time() - record["started_unix"]) / 60
            brains.append({"file": brain.name, "steps": situations, "minutes": round(minutes, 2)})
            (run.models / "brains.json").write_text(run.listing(brains))
            if number % exams and not last:
                print(f"round {number + 1:2d}, {situations / 1e6:.2f}M situations, {minutes:4.1f} min: off by " + "  ".join(f"{level} {distance[i][0]:.2f}" for i, level in enumerate(levels)), flush=True)
                continue
            marks = exam(app, brain, levels, exam_episodes, workers)
            history.append(marks.assign(round=number + 1, situations=situations, minutes=round(minutes, 2), distance=[distance[i][0] for i in range(len(levels))], misjudged=[distance[i][1] for i in range(len(levels))]))
            pd.concat(history).to_csv(run.data / "teaching.csv", index=False)
            print(f"round {number + 1:2d}, {situations / 1e6:.2f}M situations, {minutes:4.1f} min: " + "  ".join(f"{m.level} {m.successes}" for m in marks.itertuples()), flush=True)

        there = [*levels, COURSE]
        jobs = [Drive(str(app), level, "", str(pupil), difficulty, practice, SEED + 1000 * seed + 900 + 2 * i + half, f"{scratch}/journey_{level}_{half}.npz", cars, journey)
                for i, level in enumerate(there) for half, (difficulty, practice) in enumerate(((1.0, 0.7), (1.0, 0.7) if level == COURSE else (0.8, 0.7)))]
        explained = appraise(critic, list(pool.map(follow, jobs)), there, sweeps, steps // 4, seed)
        save(policy, critic, run.checkpoints / BEHAVIOR, f"{BEHAVIOR}-{situations}")
        record["critic_explains"] = explained
        print("the critic explains " + "  ".join(f"{level} {share:.2f}" for level, share in explained.items()), flush=True)
    run.final_model.write_bytes(brain.read_bytes())
    record.update({"ended": meta.now(), "minutes": round((time.time() - record["started_unix"]) / 60, 2), "final_step": situations})
    run.meta.write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a new run id, such as Taught_s1")
    parser.add_argument("--teachers", nargs="+", required=True, metavar="LEVEL=RUN", help="the run whose brain passed each level")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--steps", type=int, default=1500, help="steps of learning in every round; three times as many in the last one")
    parser.add_argument("--workers", type=int, default=6, help="apps at a time; 3 beside a training")
    parser.add_argument("--units", type=int, default=UNITS, help="size of each of the three layers")
    parser.add_argument("--exams", type=int, default=3, help="rounds from one exam to the next")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    teach(Run(args.run), dict(pair.split("=", 1) for pair in args.teachers), args.rounds, args.steps, args.workers, args.units, args.seed, exams=args.exams)


if __name__ == "__main__":
    main()
