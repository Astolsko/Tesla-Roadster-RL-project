"""Starts one training run, watches over it, and leaves everything needed to judge it in artifacts/<run id>.

    python -m rocketcar.train configs/Drive.yaml --run Drive_s1 --seed 1
    python -m rocketcar.train --run Drive_s1 --resume        # goes on where it stopped, with the settings it had

ML-Agents does the training. This adds what a run needs around it: a build and a reward file of its own that later edits
cannot touch, meta.json, a system log, alerts, the time limit, and the list of brains that the app shows.
"""
import argparse
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import psutil
import yaml

from . import meta, paths
from .alerts import Alert, system_alerts, training_alerts
from .data import Training, brains, last, system, training_minutes
from .paths import Run

SAMPLE_SECONDS = 30.0
GONE_SECONDS = 20.0          # a run that ends closes Unity some seconds before the trainer has saved everything
MIN_STEPS_PER_CAR = 64       # in every update
GB = 1024 ** 3


def set_values(config: dict, changes: list[str]) -> None:
    """Applies changes such as behaviors.RocketCar.max_steps=2e6. A misspelt name is an error."""
    for change in changes:
        path, value = change.split("=", 1)
        *parents, name = path.split(".")
        section = config
        for parent in parents:
            section = section[parent]
        if name not in section:
            raise KeyError(f"{path} is not in the config. There: {', '.join(section)}")
        new = yaml.safe_load(value)
        section[name] = type(section[name])(float(new)) if type(section[name]) in (int, float) else new


def reward_file(level: str, changes: list[str]) -> str:
    """The level's reward weights, with single ones changed for an experiment, such as crash=-0.6. In a run on several levels Slot.crash=-0.6 changes only that of the slot."""
    weights = json.loads((paths.REWARDS / f"{level}.json").read_text())
    for change in changes:
        name, value = change.split("=", 1)
        only, _, name = name.rpartition(".")
        if only and only != level:
            continue
        if name not in weights:
            raise KeyError(f"{name} is not a reward of {level}. There: {', '.join(weights)}")
        weights[name] = float(value)
    return json.dumps(weights, indent=2) + "\n"


def save_rewards(run: Run, levels: list[str], changes: list[str]) -> dict:
    """Gives the run weights of its own, which later edits cannot touch: one file, or a folder with one for each of several levels. Returns what meta.json says about them."""
    for change in changes:
        only = change.split("=", 1)[0].rpartition(".")[0]
        if only and only not in levels:
            raise KeyError(f"{change}: {only} is not a level of this run. There: {', '.join(levels)}")
    if len(levels) == 1:
        run.rewards(levels[0]).write_text(reward_file(levels[0], changes))
    else:
        for level in levels:
            run.rewards(level, several=True).parent.mkdir(exist_ok=True)
            run.rewards(level, several=True).write_text(reward_file(level, changes))
    return saved_rewards(run, levels)


def saved_rewards(run: Run, levels: list[str]) -> dict:
    if len(levels) == 1:
        return {"reward_weights": json.loads(run.rewards(levels[0]).read_text())}
    return {"reward_weights": {}, "reward_weights_by_level": {level: json.loads(run.rewards(level, several=True).read_text()) for level in levels}}


def free_ports(count: int) -> int:
    """The first of several free ports in a row. Runs side by side must not share any."""
    for base in range(20000 + 16 * os.getpid() % 38000, 60000, count):      # two runs started together look in different places
        try:
            for port in range(base, base + count):
                with socket.socket() as s:
                    s.bind(("localhost", port))
            return base
        except OSError:
            continue
    raise RuntimeError("no free ports")


def resolve(config: dict, run: Run, seed: int, parent: str | None, resume: bool, app: Path) -> dict:
    """The complete configuration for mlagents-learn, with nothing left to the command line."""
    config = json.loads(json.dumps(config))
    car = config.pop("rocketcar")
    env = config.setdefault("env_settings", {})
    buffer = config["behaviors"][paths.BEHAVIOR]["hyperparameters"]["buffer_size"]
    cars = car["cars"] * env["num_envs"]
    if buffer / cars < MIN_STEPS_PER_CAR:
        raise ValueError(f"{cars} cars share a buffer of {buffer}: {buffer / cars:.0f} steps per car and update, at least {MIN_STEPS_PER_CAR} are needed")
    dealt = car.get("levels") or [car["level"]]       # a level named twice gets twice as many cars
    if len(dealt) > car["cars"]:
        raise ValueError(f"{car['cars']} cars in every process are not enough for {len(dealt)} levels")
    env.update({
        "env_path": str(app), "seed": seed, "base_port": free_ports(env["num_envs"]),
        "env_args": ["--level", ",".join(paths.known_as(level, app) for level in dealt), "--cars", str(car["cars"]), "--difficulty", str(float(car["difficulty"])),
                     "--adapt", str(int(car["adapt"])), "--rewards", str(run.folder / "rewards.json" if len(set(dealt)) == 1 else run.folder / "rewards"),
                     # builds of earlier runs do not know these
                     *(text for name in ("practice", "patience") if car.get(name) for text in ("--" + name, str(float(car[name]))))],
    })
    config["checkpoint_settings"] = {"run_id": run.id, "results_dir": str(paths.CHECKPOINTS), "resume": resume, "initialize_from": parent}
    return config


def settings_of(run: Run) -> dict:
    """The configuration a run was started with, in the form that train() takes."""
    record = json.loads(run.meta.read_text())
    config = yaml.safe_load(run.config.read_text())
    config["rocketcar"] = {"level": record["level"], **({"levels": record["cars_go_to"]} if "cars_go_to" in record else {}), "cars": record["cars_per_process"], "difficulty": record["difficulty"], "adapt": record["adaptive_difficulty"],
                           "practice": record.get("practice", 0.0), "patience": record.get("patience", 0.0)}
    return config


def pause_before(run: Run, record: dict) -> dict:
    """The time since the run last did something, and the saved step from which it goes on."""
    updates = run.data / "updates.csv"
    times = pd.read_csv(updates)["time"] if updates.exists() else []
    saved = [int(f.stem.rsplit("-", 1)[1]) for f in (run.checkpoints / paths.BEHAVIOR).glob(f"{paths.BEHAVIOR}-*.pt")]
    if not saved:
        raise FileNotFoundError(f"{run.id} has no saved brain in {run.checkpoints}. Start it again under a new name")
    return {"stopped": float(last(times, record["started_unix"])), "resumed": time.time(), "from_step": max(saved), **meta.code()}


class Watch:
    """Looks after a running trainer."""

    def __init__(self, run: Run, trainer: subprocess.Popen, processes: int, record: dict):
        self.run, self.trainer, self.processes, self.record, self.began = run, trainer, processes, record, time.time()
        self.tree: dict[int, psutil.Process] = {}
        self.players_seen, self.gone_since = False, None
        self.current: set[str] = set()
        self.last_step, self.last_progress = 0, time.time()
        path = run.data / "system.csv"
        new = not path.exists()
        self.system_file = path.open("a", newline="", buffering=1)
        self.rows = csv.writer(self.system_file)
        if new:
            self.rows.writerow(["minutes", "step", "steps_per_second", "cpu_percent", "run_cores", "run_memory_gb", "memory_used_gb", "swap_gb"])
        self.last_update = self.newest_update()
        psutil.cpu_percent()      # the first call only starts the clock

    def newest_update(self) -> tuple[int, float]:
        """The step and the time of the trainer's last update. Reads only the end of the file."""
        path = self.run.data / "updates.csv"
        if path.exists():
            with path.open("rb") as file:
                file.seek(max(0, path.stat().st_size - 200))
                lines = file.read().decode(errors="replace").splitlines()
            cells = lines[-1].split(",") if lines else []
            if len(cells) == 3 and cells[0].isdigit() and float(cells[1]) >= self.began:      # not from before a break
                return int(cells[0]), float(cells[1])
        return 0, time.time()

    def processes_alive(self) -> list[psutil.Process]:
        try:
            root = psutil.Process(self.trainer.pid)
            for process in [root, *root.children(recursive=True)]:
                self.tree.setdefault(process.pid, process)
        except psutil.NoSuchProcess:
            pass
        return [p for p in self.tree.values() if p.is_running() and p.status() != psutil.STATUS_ZOMBIE]

    def sample(self) -> list[Alert]:
        now, (step, updated) = time.time(), self.newest_update()
        cores = memory = players = 0.0
        for process in self.processes_alive():
            try:
                cores += process.cpu_percent() / 100.0
                memory += process.memory_info().rss
                players += process.name() == paths.binary().name
            except psutil.Error:
                continue
        step_then, updated_then = self.last_update
        speed = (step - step_then) / (updated - updated_then) if step > step_then > 0 and updated > updated_then else 0.0
        self.last_update = (step, updated)
        virtual = psutil.virtual_memory()
        self.rows.writerow([round(training_minutes(now, self.record), 3), step, round(speed, 1), psutil.cpu_percent(), round(cores, 2),
                            round(memory / GB, 3), round((virtual.total - virtual.available) / GB, 3), round(psutil.swap_memory().used / GB, 3)])
        if step > self.last_step:
            self.last_step, self.last_progress = step, now
        if players >= self.processes:
            self.players_seen, self.gone_since = True, None
        elif self.players_seen and self.gone_since is None:
            self.gone_since = now       # the next look will tell whether the run has just ended
        expected = self.processes if self.gone_since is not None and now - self.gone_since > GONE_SECONDS else 0
        return training_alerts(Training(self.run)) + system_alerts(system(self.run), (now - self.last_progress) / 60, int(players), expected)

    def report(self, alerts: list[Alert]) -> None:
        """Says it once when something starts to go wrong, not every time it is looked at."""
        for alert in alerts:
            if alert.name not in self.current:
                line = f"{meta.now()}  {'SERIOUS ' if alert.serious else ''}{alert.name}: {alert.message}"
                print("ALERT", line, flush=True)
                with (self.run.folder / "alerts.log").open("a") as log:
                    log.write(line + "\n")
        self.current = {alert.name for alert in alerts}

    def collect_brains(self) -> None:
        """Copies new checkpoints to the artifacts and lists them for the app's crowd view."""
        known = brains(self.run).to_dict("records")
        names = {b["file"] for b in known}
        new = [f for f in (self.run.checkpoints / paths.BEHAVIOR).glob("*.onnx") if f.name not in names and time.time() - f.stat().st_mtime > 1.0]
        if not new:
            return
        for file in new:
            shutil.copy2(file, self.run.models / file.name)
            steps = int(file.stem.rsplit("-", 1)[1])
            known.append({"file": file.name, "steps": steps, "minutes": round(max(0.0, training_minutes(file.stat().st_mtime, self.record)), 2) if steps else 0.0})
        known.sort(key=lambda b: b["steps"])
        unfinished = self.run.models / "brains.json.new"
        unfinished.write_text(self.run.listing(known))
        unfinished.rename(self.run.models / "brains.json")      # the app may be reading it

    def stop(self) -> None:
        """Like Ctrl-C in a terminal: ML-Agents saves the brain, closes Unity and ends."""
        if self.trainer.poll() is None:
            self.trainer.send_signal(signal.SIGINT)
            try:
                self.trainer.wait(timeout=90)
            except subprocess.TimeoutExpired:
                self.trainer.kill()

    def clean_up(self) -> None:
        """A trainer that dies can leave its Unity processes running."""
        psutil.wait_procs(self.processes_alive(), timeout=15)
        for process in self.processes_alive():
            print(f"stopping leftover process {process.pid} ({process.name()})", flush=True)
            process.kill()


def train(config: dict, run: Run, seed: int, parent: str | None = None, minutes: float = 180.0, resume: bool = False, purpose: str = "",
          sample_seconds: float = SAMPLE_SECONDS, extra_env_args: tuple = (), rewards: tuple = ()) -> dict:
    if run.meta.exists() and not resume:
        raise FileExistsError(f"{run.folder} already holds a run. Choose a new run id, or continue it with --resume")
    if parent and not resume:
        Run(parent).check_fit()
    for folder in (run.data, run.plots, run.models, run.videos, run.log.parent):
        folder.mkdir(parents=True, exist_ok=True)
    level, dealt = config["rocketcar"]["level"], config["rocketcar"].get("levels")
    levels = list(dict.fromkeys(dealt or [level]))
    weights = saved_rewards(run, levels) if resume else save_rewards(run, levels, list(rewards))
    before = json.loads(run.meta.read_text()) if resume else {}
    app = Path(before["app"]) if resume else meta.keep_app()
    if resume and config["rocketcar"]["adapt"]:
        # The app starts afresh, so it has to be told how far the difficulty had come.
        reached = last(Training(run).get("Curriculum/Difficulty"), config["rocketcar"]["difficulty"])
        config["rocketcar"]["difficulty"] = round(reached, 1)
    resolved = resolve(config, run, seed, parent, resume, app)
    resolved["env_settings"]["env_args"] += extra_env_args
    run.config.write_text(yaml.safe_dump(resolved, sort_keys=False))
    processes = resolved["env_settings"]["num_envs"]
    first = {"purpose": purpose, "parent_run": parent, "started": meta.now(), "started_unix": time.time(), **meta.code()}
    if resume:
        first = {**{name: before[name] for name in first}, "breaks": before.get("breaks", []) + [pause_before(run, before)]}
    used = training_minutes(time.time(), first)
    if used >= minutes:
        raise ValueError(f"{run.id} has already trained for {used:.1f} minutes. Give it a higher limit with --minutes")
    record = {
        "run_id": run.id, "level": level, **({"levels": levels, "cars_go_to": dealt} if dealt else {}), "seed": seed, **first, "app": str(app), "app_id": app.parent.name,
        "controls": before.get("controls", 1) if resume else paths.CONTROLS, "senses": before.get("senses", 1) if resume else paths.SENSES.get(level, 1), "ended": None, "stopped_because": None, "minutes": None, "final_step": None,
        "cars_per_process": config["rocketcar"]["cars"], "processes": processes, "cars": config["rocketcar"]["cars"] * processes,
        **weights, "difficulty": config["rocketcar"]["difficulty"],
        "adaptive_difficulty": config["rocketcar"]["adapt"], "practice": config["rocketcar"].get("practice", 0.0),
        "patience": config["rocketcar"].get("patience", 0.0), "versions": meta.versions(), "machine": meta.machine(), "config": resolved,
    }
    run.meta.write_text(json.dumps(record, indent=2) + "\n")
    if meta.code()["uncommitted_changes"]:
        print("NOTE: there are uncommitted changes, so meta.json does not name the exact code", flush=True)

    with run.log.open("a" if resume else "w") as log:
        trainer = subprocess.Popen(
            [sys.executable, "-m", "rocketcar.quick", str(run.config)], stdout=log, stderr=subprocess.STDOUT, cwd=paths.ROOT,
            env={**os.environ, paths.LOG_FOLDER: str(run.data)}, start_new_session=True)
    subprocess.Popen(["caffeinate", "-i", "-w", str(trainer.pid)])      # ends with the trainer
    print(f"{run.id}: {record['cars']} cars in {processes} processes, at most {minutes - used:.3g} minutes. Log: {run.log}\nLive curves: make tensorboard", flush=True)

    watch = Watch(run, trainer, processes, record)
    because, next_sample, deadline = "", time.time() + 5.0, time.time() + 60 * (minutes - used)
    try:
        while trainer.poll() is None:
            time.sleep(1.0)
            watch.collect_brains()
            if time.time() >= deadline:
                because = f"time limit of {minutes:g} minutes"
                break
            if time.time() < next_sample:
                continue
            next_sample += sample_seconds
            try:
                alerts = watch.sample()
                watch.report(alerts)
            except Exception:      # a fault in the watching must not cost hours of training
                traceback.print_exc()
                continue
            serious = [a for a in alerts if a.serious]
            if serious:
                because = f"alert, {serious[0].name}: {serious[0].message}"
                break
    except KeyboardInterrupt:
        because = "stopped by hand"
    finally:
        watch.stop()
        watch.clean_up()
    because = because or ("reached max_steps" if trainer.returncode == 0 else f"the trainer failed with exit code {trainer.returncode}")

    time.sleep(1.1)                # the last checkpoint must be old enough to be collected
    watch.collect_brains()
    final = run.checkpoints / f"{paths.BEHAVIOR}.onnx"
    if final.exists():
        shutil.copy2(final, run.final_model)
    saved = brains(run)
    record.update({"ended": meta.now(), "minutes": round(training_minutes(time.time(), record), 2), "stopped_because": because, "final_step": int(last(saved["steps"], 0))})
    run.meta.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{run.id}: {because}. {record['final_step']:,} steps in {record['minutes']:.1f} minutes, {len(saved)} brains in {run.models}", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, nargs="?", help="such as configs/Drive.yaml; not needed with --resume")
    parser.add_argument("--run", required=True, help="a new run id, such as Drive_s1")
    parser.add_argument("--seed", type=int, help="1 if not given; a resumed run keeps its own")
    parser.add_argument("--parent", help="run id whose brain to start from")
    parser.add_argument("--minutes", type=float, default=180.0, help="time limit for the whole run, breaks not counted; 180 is the most a run may take")
    parser.add_argument("--purpose", default="", help="one line for meta.json")
    parser.add_argument("--resume", action="store_true", help="go on with a run that was stopped, with its own settings")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="change single values of the config")
    parser.add_argument("--reward", nargs="*", default=[], metavar="NAME=VALUE", help="change single reward weights for this run only")
    args = parser.parse_args()
    if not 0 < args.minutes <= 180:
        parser.error("a run may take 3 hours at most")
    run = Run(args.run)
    if args.resume:
        if args.reward or args.parent or args.config or args.seed is not None:
            parser.error("a resumed run keeps its configuration, seed, parent and rewards")
        config, seed = settings_of(run), json.loads(run.meta.read_text())["seed"]
    elif args.config:
        config, seed = yaml.safe_load(args.config.read_text()), 1 if args.seed is None else args.seed
    else:
        parser.error("which configuration? For example configs/Drive.yaml")
    set_values(config, args.set)
    record = train(config, run, seed, args.parent, args.minutes, args.resume, args.purpose, rewards=args.reward)
    sys.exit(1 if "failed" in record["stopped_because"] or "alert" in record["stopped_because"] else 0)


if __name__ == "__main__":
    main()
