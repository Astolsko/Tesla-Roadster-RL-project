"""Every graph must draw from any run, good or bad. The runs here are invented and live in a temporary folder."""
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from rocketcar import paths, plots, plots_project
from rocketcar.alerts import reward_without_success, system_alerts, training_alerts
from rocketcar.data import COURSE, COURSE_PARTS, REWARD_TERMS, Training, tiers_of
from rocketcar.evaluate import PAST_THE_ZIGZAG
from rocketcar.monitor import line
from rocketcar.paths import Run
from rocketcar.stats import wilson

TIERS = {"easy": 0.0, "medium": 0.5, "hard": 1.0}


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ARTIFACTS", tmp_path)
    monkeypatch.setenv("ROCKETCAR_ARTIFACTS", str(tmp_path))      # for the processes that draw
    monkeypatch.setattr(plots_project.Project, "run", Run("project"))
    return tmp_path


def invent(run_id: str, learns: bool = True, level: str = "Drive", seed: int = 1, summaries: int = 60, practice: float = 0.0, **weights: float) -> Run:
    """A run that learns, or one in which the car never once reaches the goal."""
    run, dice = Run(run_id), np.random.default_rng(seed)
    for f in (run.data, run.plots, run.models):
        f.mkdir(parents=True)
    run.meta.write_text(json.dumps({
        "run_id": run_id, "level": level, "seed": seed, "started_unix": 1000.0, "ended": "now", "stopped_because": "test", "minutes": 10.0, "final_step": 50000 * summaries,
        "cars": 200, "cars_per_process": 50, "processes": 4, "practice": practice, "machine": {"cores": 10}, "config": {"behaviors": {"RocketCar": {"max_steps": 3e6}}},
        # The runs before the landing reward was added do not have it
        "reward_weights": {"success": 1.0, "progress": 0.4, "time": -0.5, "fall": -1.0, "crash": -0.6, "flipped": -0.5, **({"landing": 0.1} if learns else {}), **weights}}))
    rows = []
    for i in range(summaries):
        skill = 0.95 / (1 + np.exp(-(i - summaries / 3) / 5)) if learns else 0.0
        values = {"Environment/Cumulative Reward": -1.5 + 2.8 * skill, "Task/Success": skill, "Task/Crash": 0.3 * (1 - skill), "Task/Fall": 0.7 * (1 - skill),
                  "Curriculum/Difficulty": min(1.0, i / summaries), "Policy/Entropy": 1.42 - 0.01 * i, "Policy/Learning Rate": 3e-4 * (1 - i / summaries), "Policy/Epsilon": 0.2,
                  "Policy/Beta": 5e-3, "Losses/Policy Loss Signed": dice.normal(0, 0.01), "Losses/Value Loss": 0.1, "Losses/Total Loss": 0.05, "Diagnostics/Approx KL": 0.015,
                  "Diagnostics/Clip Fraction": 0.05, "Diagnostics/Explained Variance": 0.8, "Diagnostics/Grad Norm": 0.3, **{f"Reward/{t}": 0.1 for t in REWARD_TERMS},
                  **({"Task/Reward": -1.6 + 2.8 * skill, "Practice/Success": min(1.0, 2 * skill)} if practice else {}),
                  **({"Task/Past Wall": skill} if plots.wall(level, 1.0) else {})}
        for stat, mean in values.items():
            mean += dice.normal(0, 0.01) * (stat.startswith("Environment"))
            rows.append([50000 * (i + 1), 1000 + 10 * (i + 1), stat, mean, 0.5, 700, mean - 0.1, mean + 0.1])
    pd.DataFrame(rows, columns=["step", "time", "stat", "mean", "std", "count", "min", "max"]).to_csv(run.data / "training_stats.csv", index=False)
    steps = 50000 * summaries
    pd.DataFrame({"step": np.arange(1, 71) * steps // 70, "time": 1000 + np.arange(1, 71) * 9.0, "seconds": 1.0}).to_csv(run.data / "updates.csv", index=False)
    pd.DataFrame({"minutes": np.arange(1, 21) / 2, "step": np.arange(1, 21) * steps // 20, "steps_per_second": 10000, "cpu_percent": 40, "run_cores": 3.5, "run_memory_gb": 2.0,
                  "memory_used_gb": 12, "swap_gb": 0.0}).to_csv(run.data / "system.csv", index=False)
    pd.DataFrame({"step": dice.integers(0, steps, 4000), "decisions_to_end": 5, "predicted": dice.normal(0, 1, 4000), "actual": dice.normal(0, 1, 4000)}).to_csv(
        run.data / "value_calibration.csv", index=False)
    checkpoints = [0, steps // 2, steps]
    (run.models / "brains.json").write_text(json.dumps({"run": run_id, "brains": [{"file": f"{s}.onnx", "steps": s, "minutes": s / steps * 10} for s in checkpoints]}))

    def episodes(n, tier, rate, step):
        start, goal = dice.uniform(-20, 20, (n, 2)), dice.uniform(-20, 20, (n, 2))
        won = dice.random(n) < rate
        end = np.where(won[:, None], goal + dice.normal(0, 0.5, (n, 2)), dice.uniform(-26, 26, (n, 2)))
        return pd.DataFrame({
            "step": step, "tier": tier, "episode": np.arange(n), "difficulty": TIERS[tier], "start_x": start[:, 0], "start_z": start[:, 1], "goal_x": goal[:, 0], "goal_z": goal[:, 1],
            "outcome": np.where(won, "success", dice.choice(["crash", "fall", "timeout", "flipped"], n)), "time": dice.uniform(3, 12, n), "arrival_speed": np.where(won, 2.0, np.nan),
            "position_error": 0.5, "landing_speed": np.nan, "landing_tilt": np.nan, "final_x": end[:, 0], "final_z": end[:, 1], "reward": 0.5})

    def summary(table, kind):
        k = int((table["outcome"] == "success").sum())
        low, high = wilson(k, len(table))
        return {"step": table["step"][0], "tier": table["tier"][0], "episodes": len(table), "successes": k, "rate": k / len(table), "low": low, "high": high, "set": kind}

    final = [episodes(500, t, 0.93 if learns else 0.0, steps) for t in TIERS]
    pd.concat(final).to_csv(run.data / "eval_final.csv", index=False)
    pd.DataFrame([summary(episodes(100, t, (0.9 * s / steps) if learns else 0.0, s), "checkpoint") for s in checkpoints for t in TIERS] + [summary(f, "final") for f in final]).to_csv(
        run.data / "eval_summary.csv", index=False)
    paths_ = []
    for table in final:
        for e in table.head(50).itertuples():
            t = np.linspace(0, e.time, 30)
            paths_.append(pd.DataFrame({"tier": e.tier, "episode": e.episode, "time": t, "x": np.interp(t, (0, e.time), (e.start_x, e.final_x)), "y": 0.6,
                                        "z": np.interp(t, (0, e.time), (e.start_z, e.final_z)), "speed": 5.0, "roll": 0.0, "pitch": 1.0, **{a: 0.3 for a in plots.ACTUATORS}}))
    pd.concat(paths_).to_csv(run.data / "eval_traces.csv", index=False)
    return run


def invent_course(run_id: str, learns: bool = True) -> Run:
    """A run on the course, with two small levels practised beside it."""
    run, dice, beside = invent(run_id, learns, COURSE, practice=0.7), np.random.default_rng(5), ("Drive", "Wall")
    meta = json.loads(run.meta.read_text())
    weights = {**meta.pop("reward_weights"), "checkpoint": 0.4}
    run.meta.write_text(json.dumps({**meta, "levels": [COURSE, *beside], "cars_go_to": [COURSE, COURSE, "Drive", COURSE, "Wall"], "reward_weights": {},
                                    "reward_weights_by_level": {level: weights if level == COURSE else {"success": 1.0, "progress": 0.4} for level in (COURSE, *beside)}}))
    stats = pd.read_csv(run.data / "training_stats.csv")
    same = lambda name: stats[stats["stat"] == "Task/Success"].assign(stat=name)
    names = [*(f"{level}/{what}" for level in (COURSE, *beside) for what in ("Success", "Practice Success", "Difficulty")), *(f"{group}/{part}" for group in ("Whole Way", "From Here") for part in COURSE_PARTS)]
    pd.concat([stats, *map(same, names)]).to_csv(run.data / "training_stats.csv", index=False)
    summary, final, traces = (pd.read_csv(run.data / f"eval_{name}.csv") for name in ("summary", "final", "traces"))
    course = final.query("tier == 'hard'").assign(level=COURSE)
    course["stage"] = np.where(course["outcome"] == "success", 16, dice.integers(0, 16, len(course)))
    pd.concat([course, *(final.assign(level=level) for level in beside)]).to_csv(run.data / "eval_final.csv", index=False)
    pd.concat([summary.query("tier == 'hard'").assign(level=COURSE), *(summary.query("set == 'final' or tier == 'hard'").assign(level=level) for level in beside)]).to_csv(run.data / "eval_summary.csv", index=False)
    pd.concat([traces.query("tier == 'hard'").assign(level=COURSE), *(traces.assign(level=level) for level in beside)]).to_csv(run.data / "eval_traces.csv", index=False)
    steps = [b["steps"] for b in json.loads((run.models / "brains.json").read_text())["brains"]]
    checkpoints = pd.concat([course.head(100).assign(step=step, stage=np.arange(100) % 17 if step else 0) for step in steps])
    pd.concat([checkpoints, *(checkpoints.assign(level=level, stage=1) for level in beside)]).to_csv(run.data / "eval_checkpoints.csv", index=False)
    pd.concat([pd.DataFrame({"step": step, "tier": "hard", "start_stage": np.arange(160) % 16, "stage": np.arange(160) % 16 + (1 if step else 0), "outcome": "crash"}) for step in steps]).to_csv(
        run.data / "eval_practice.csv", index=False)
    pd.concat([pd.DataFrame({"env_seed": 1, "episode": e, "hit": int(e == 0), "time": np.arange(9) / 9, "x": -38.0, "z": np.linspace(-40, -31 if e == 0 else -11, 9)}) for e in range(6)]).to_csv(run.data / "eval_zigzag.csv", index=False)
    pd.concat([pd.DataFrame({"step": step, "obstacle": list(COURSE_PARTS), "worth": np.linspace(-0.2, 0.8, len(COURSE_PARTS)), "situations": 50}) for step in steps]).to_csv(run.data / "critic.csv", index=False)
    return run


def drawn(run: Run, name: str) -> bool:
    files = [run.plots / f"{name}.{ending}" for ending in ("png", "pdf", "csv")]
    return all(f.exists() and f.stat().st_size > 0 for f in files) and len(pd.read_csv(files[2])) > 0


SPEC = ("reward_curve reward_curve_wallclock loss_curves ppo_health schedules outcomes_stacked reward_components value_calibration curriculum throughput dashboard "
        "eval_success_vs_steps eval_success_wallclock success_by_difficulty spawn_heatmap landing_scatter time_to_goal landing_quality trajectories behaviour_trace").split()


def test_a_run_gives_all_graphs_of_the_spec(folder):
    run = invent("good")
    skipped = plots.draw_all(run.id)
    assert skipped == []
    assert [name for name in SPEC if not drawn(run, name)] == []


COURSE_ONLY = ("obstacles_in_training", "how_far", "where_it_ends", "learnt_backwards", "worth_of_the_way", "between_the_pillars")


def test_a_run_on_the_course_gives_all_graphs_and_some_of_its_own(folder):
    run = invent_course("course")
    assert plots.draw_all(run.id) == []
    assert [name for name in (*SPEC, *COURSE_ONLY) if not drawn(run, name)] == []
    shown = {name: pd.read_csv(run.plots / f"{name}.csv") for name in (*SPEC, *COURSE_ONLY)}
    assert len(shown["trajectories"]["episode"].unique()) == 50 and shown["time_to_goal"]["tier"].unique().tolist() == ["hard"], "only the drives over the course itself"
    for everywhere in ("eval_success_vs_steps", "success_by_difficulty", "curriculum"):
        assert set(shown[everywhere]["level"]) == {COURSE, "Drive", "Wall"}, everywhere
    far = shown["how_far"].pivot(index="step", columns="obstacle", values="share").loc[:, list(COURSE_PARTS)]
    assert (far.iloc[0] == 0).all() and far.iloc[1].is_monotonic_decreasing, "nobody gets past an obstacle without the ones before it"
    alone = shown["learnt_backwards"].pivot(index="obstacle", columns="step", values="past")
    assert alone.iloc[:, 0].max() == 0 and alone.loc["Wall"].tolist()[1:] == [1, 1] and alone.loc["Zigzag"].iloc[1] == pytest.approx(1 / 3), "one goal further on is past the wall, but only from the last row past the zigzag"
    ends, final = shown["where_it_ends"].set_index("obstacle"), pd.read_csv(run.data / "eval_final.csv").query("level == @COURSE")
    assert ends[["crash", "fall", "timeout", "flipped"]].to_numpy().sum() == (final["outcome"] != "success").sum()
    assert ends.loc["Loop", "arrived"] == (final["stage"] >= 4).sum(), "past the ramp"
    r = plots.Results(run.id)
    assert "60% of the cars" in r.beside and "Drive, Wall" in r.beside and r.weights["checkpoint"] == 0.4
    assert plots.Results(invent("alone").id).beside == ""


def test_the_course_is_the_same_in_the_app_and_in_the_graphs():
    course = json.loads(paths.COURSE_LAYOUT.read_text())
    goals = [goal["Obstacle"] for goal in course["Goals"]]
    assert {name: max(i for i, g in enumerate(goals) if g == name) for name in dict.fromkeys(goals)} == COURSE_PARTS and list(dict.fromkeys(goals)) == list(COURSE_PARTS)
    assert tiers_of(COURSE) == ["hard"] and tiers_of("Drive") == list(TIERS)
    source = (paths.ROOT / "unity/Assets/Scripts/Levels/LevelCourse.cs").read_text()
    lanes = re.search(r"LaneA = (\S+)f, LaneB = (\S+)f, LaneC = (\S+)f", source).groups()
    assert tuple(map(float, lanes)) == tuple(plots.LANES.values())
    assert max(goal["Point"][2] for goal in course["Goals"] if goal["Obstacle"] == "Zigzag") == PAST_THE_ZIGZAG
    source = (paths.ROOT / "unity/Assets/Scripts/Levels/Level.cs").read_text() + (paths.ROOT / "unity/Assets/Scripts/Car/CarSpec.cs").read_text()
    bay = re.search(r"BayWidth = (\S+)f, BayLength = (\S+)f", source).groups()
    assert tuple(map(float, bay)) == plots.BAY and 2 * float(re.search(r"HalfWidth = (\S+)f", source)[1]) == pytest.approx(plots.CAR_WIDTH)


def test_graphs_of_a_run_with_practice_are_about_whole_episodes(folder):
    run = invent("practising", practice=0.3)
    assert plots.draw_all(run.id) == []
    reward = pd.read_csv(run.plots / "reward_curve.csv")
    assert set(reward["statistic"]) == {"Task/Reward"}, "ML-Agents' own average counts practice episodes too"
    assert set(pd.read_csv(run.plots / "curriculum.csv")["statistic"]) == {"Task/Success", "Practice/Success", "Curriculum/Difficulty"}
    results = plots.Results("practising")
    assert "30% of all" in results.practice and results.practice in results.caption(results.practice)
    assert plots.Results(invent("whole").id).practice == ""


def test_which_part_of_the_way_to_the_ceiling_is_learnt_first(folder):
    run = invent("ceiling", level="Ceiling")
    #          climbing, rolling up, before the marker, at it, rolling back, coming down, near the goal
    rolled, stage = [0, 90, 180, 180, 270, 360, 0], [0, 0, 0, 1, 1, 1, 1]
    rows = [pd.DataFrame({"step": step, "tier": "easy", "start_x": 0.0, "start_y": 1.0, "start_z": 0.0, "goal_x": 0.0, "goal_z": 20.0, "start_stage": stage, "start_rolled": rolled,
                          "outcome": ["success" if i >= learnt else "crash" for i in range(7)]}) for step, learnt in ((0, 6), (1_000_000, 3), (2_000_000, 0))]
    pd.concat(rows * 12).to_csv(run.data / "eval_practice.csv", index=False)
    pd.DataFrame({"step": np.repeat([0, 1_000_000, 2_000_000], 10), "tier": "easy", "outcome": "crash"}).to_csv(run.data / "eval_checkpoints.csv", index=False)
    assert plots.draw_all(run.id, ["learnt_backwards", "trajectories"]) == [] and drawn(run, "trajectories")
    table = pd.read_csv(run.plots / "learnt_backwards.csv").pivot(index="step", columns="part", values="success").drop(columns="On the ground, the usual start")
    assert table.sum(axis=1).tolist() == [1, 4, 7] and table.loc[0, "Near the goal"] == 1 and table.loc[1_000_000, "On the ceiling, at the marker"] == 1


def test_only_a_way_that_was_learnt_from_its_end_is_called_learnt_backwards():
    def learnt(*first: float) -> bool:      # the brain that first manages each part, from the beginning of the way to its end
        return plots.from_the_end(pd.DataFrame({step: [1.0 if step >= f else 0.3 for f in first] for step in (0, 1, 2, 3)}))

    assert learnt(3, 2, 1, 0) and learnt(2, 2, 0, 0) and learnt(9, 9, 1, 0), "parts that no brain manages come last"
    assert not learnt(1, 2, 3, 0), "as on CarPark, where the whole flight worked before its single parts did"
    assert not learnt(0, 1)


def test_the_pillars_and_the_loop_are_where_the_app_has_them():
    source = (paths.ROOT / "unity/Assets/Scripts/Levels/Levels.cs").read_text()
    shared = (paths.ROOT / "unity/Assets/Scripts/Levels/Level.cs").read_text()
    zigzag, loop = (source[source.index(f"class {name}"):] for name in ("LevelZigzag", "LevelLoop"))
    number = lambda text, pattern: tuple(float(v.rstrip("f")) for v in re.search(pattern, text).groups())
    first, apart = number(zigzag, r"FirstRow = (\S+), Apart = ([\d.]+)")
    rows, = number(zigzag, r"Rows = (\d+)")
    assert plots.PILLAR_ROWS == tuple(first + apart * row for row in range(int(rows)))
    assert number(zigzag, r"PlatformHalfSize => new\((\d+)f") == (plots.PLATFORM_HALF_WIDTH,)
    assert number(shared, r"PillarHeight = ([\d.]+)") + number(shared, r"PillarWidth = ([\d.]+)") == (plots.PILLAR_HEIGHT, plots.PILLAR_WIDTH)
    for difficulty, gap in zip((0.0, 1.0), number(zigzag, r"Gap\(float difficulty\) => Mathf.Lerp\((\S+), ([\d.]+)")):
        pillars = plots.pillars(difficulty)
        first_row, second_row = (sorted(x for x, z in pillars if z == plots.PILLAR_ROWS[row]) for row in (0, 1))
        assert np.allclose(np.diff(first_row), gap + plots.PILLAR_WIDTH) and np.isclose(min(np.abs(np.subtract.outer(first_row, second_row)).flat), (gap + plots.PILLAR_WIDTH) / 2)
        assert max(abs(x) for x, _ in pillars) <= plots.PLATFORM_HALF_WIDTH
    assert number(loop, r"LoopX = (\S+), LoopZ = ([\d.]+)") == plots.LOOP_AT
    assert number(shared, r"LoopRadius = (\S+), LoopWidth = (\S+), LoopShift = ([\d.]+)") == (plots.LOOP_RADIUS, plots.LOOP_WIDTH, plots.LOOP_SHIFT)
    assert number(loop, r"RampZ = (\S+), RampLength = ([\d.]+)") == (plots.RAMP_FOOT, plots.RAMP_LENGTH)


def test_the_parked_cars_and_the_truck_are_where_the_app_has_them():
    source = (paths.ROOT / "unity/Assets/Scripts/Levels/Levels.cs").read_text()
    shared = (paths.ROOT / "unity/Assets/Scripts/Levels/Level.cs").read_text()
    park, road = (source[source.index(f"class {name}"):] for name in ("LevelCarPark", "LevelTraffic"))
    number = lambda text, pattern: tuple(float(v.rstrip("f")) for v in re.search(pattern, text).groups())
    assert number(park, r"Bays = (\d+), Free = (\d+), FreeRow = (\d+)") == (plots.BAYS, plots.FREE_BAY, plots.FREE_ROW)
    assert number(park, r"Rows = \{ (\S+), (\S+), (\S+), (\S+) \}") == plots.PARKED_ROWS
    assert number(shared, r"BayWidth = (\S+), BayLength = ([\d.]+)") == plots.BAY
    assert number(road, r"Lane = (\S+), Band = ([\d.]+)") == (plots.TRUCK.lane, plots.TRUCK.band)
    assert number(road, r"VehicleKind.Truck, new Vector3\(Lane, 0f, (\S+)\), 0f, ([\d.]+)") == (plots.TRUCK.start, plots.TRUCK.speed)
    assert number(road, r"VehicleKind.Bus, new Vector3\(-Lane, 0f, (\S+)\), 180f, Mathf.Lerp\(([\d.]+)f, ([\d.]+)f, difficulty") == (plots.BUS_START, *plots.BUS_SPEEDS)
    assert number(shared, r"VehicleKind.Bus => new\[\] \{ new Bounds\(new Vector3\(0f, [\d.]+f, 0f\), new Vector3\(([\d.]+)f, [\d.]+f, ([\d.]+)f") == plots.BUS_SIZE
    assert len(plots.parked_cars(1.0)) == 4 * plots.BAYS - 1 and len(plots.parked_cars(0.0)) == 4 * plots.BAYS - 3
    beside = sorted(x for x, z in plots.parked_cars(1.0) if z == plots.PARKED_ROWS[plots.FREE_ROW] and abs(x - plots.BAY[0]) < 3)
    assert np.allclose(beside, (0.0, 2 * plots.BAY[0])), "one car on each side of the free bay"


def test_flights_over_the_truck_are_drawn_as_seen_from_it(folder):
    run = invent("road", level="Traffic")
    final = pd.read_csv(run.data / "eval_final.csv").assign(traffic_time=1.0)
    final.to_csv(run.data / "eval_final.csv", index=False)
    path = pd.DataFrame({"tier": "hard", "time": [0.0, 2.0, 6.0, 7.0], "x": 2.3, "y": [0.4, 5.0, 0.4, 0.4], "z": [-44.0, -14.0, 30.0, 30.0], "speed": 5.0, "roll": 0.0, "pitch": 0.0, **{a: 0.3 for a in plots.ACTUATORS}})
    pd.concat([path.assign(episode=i) for i in range(3)]).to_csv(run.data / "eval_traces.csv", index=False)
    assert plots.draw_all(run.id, ["over_the_truck", "trajectories"]) == [] and drawn(run, "over_the_truck")
    one = pd.read_csv(run.plots / "over_the_truck.csv").query("episode == 0")
    assert one["ahead"].tolist() == [-22.0, 0.0, 28.0, 24.0], "the truck starts at -26 m, has been driving for a second and goes on at 4 m/s"


def test_where_the_cars_fly_through_the_hole(folder):
    run = invent("hole", level="Hole")
    rows = [pd.DataFrame({"step": step, "tier": "easy", "start_x": 0.0, "start_y": 5.0, "start_z": [-10, -4, 0, 10, 18], "goal_x": 0.0, "goal_z": 20.0, "start_stage": [0, 0, 0, 1, 1],
                          "start_rolled": 0.0, "outcome": ["success" if i >= learnt else "crash" for i in range(5)]}) for step, learnt in ((0, 4), (1_000_000, 0))]
    pd.concat(rows * 12).to_csv(run.data / "eval_practice.csv", index=False)
    pd.DataFrame({"step": np.repeat([0, 1_000_000], 10), "tier": "easy", "outcome": "crash"}).to_csv(run.data / "eval_checkpoints.csv", index=False)
    path = pd.DataFrame({"tier": "hard", "time": [0.0, 0.5, 1.0, 1.5], "z": [-9.0, -3.0, 1.0, 5.0], "speed": [4.0, 6.0, 8.0, 8.0], "pitch": 0.0, **{a: 0.3 for a in plots.ACTUATORS}})
    flights = [path.assign(episode=0, x=[0, 0, 1, 1], y=[1, 4, 6, 4], roll=[0, 170, -170, 180]), path.assign(episode=1, x=0, y=1, roll=0, z=[-9, -8, -7, -6])]
    pd.concat(flights).to_csv(run.data / "eval_traces.csv", index=False)
    assert plots.draw_all(run.id, ["learnt_backwards", "trajectories", "through_the_hole"]) == [] and drawn(run, "trajectories")
    table = pd.read_csv(run.plots / "learnt_backwards.csv").pivot(index="part", columns="step", values="success")
    assert table.loc["In the hole"].tolist() == [0, 1] and table[1_000_000].sum() == 5
    cars = pd.read_csv(run.plots / "through_the_hole.csv")
    assert cars["episode"].tolist() == [0], "the other one never got to the wall"
    assert cars.loc[0, ["x", "y", "roll", "speed"]].tolist() == pytest.approx([0.75, 5.5, 185, 7.5])      # three quarters of the way from one decision to the next


@pytest.mark.parametrize("level, name", [("Hole", "LevelHole"), ("Slot", "LevelSlot")])
def test_the_graphs_draw_the_hole_where_the_app_has_it(level, name):
    source = (paths.ROOT / "unity" / "Assets" / "Scripts" / "Levels" / "Levels.cs").read_text()
    lines = source[source.index(f"class {name} "):].splitlines()

    def numbers(start: str) -> list[float]:
        line = next(line for line in lines if start in line)
        return [float(n) for n in re.findall(r"(-?[\d.]+)f\b", line[line.index(start):])]

    middle, (wide, narrow, high, low), half = numbers("Vector2 Middle = ")[1], numbers("Vector2 Opening(float difficulty) => "), numbers("Vector2 PlatformHalfSize => ")[0]
    top = float(re.search(r"const float WallHeight = ([\d.]+)f", source[source.index("class LevelHole "):])[1])
    assert plots.opening(level, 0.0)[:5] == pytest.approx((middle, wide, high, top, half))
    assert plots.opening(level, 1.0)[:5] == pytest.approx((middle, narrow, low, top, half))
    assert name.lower().endswith(plots.opening(level, 1.0).name)


def test_the_most_that_an_episode_can_earn_counts_every_reward():
    def best(level: str, **changed: float) -> float | None:
        return plots.most_possible({**json.loads((paths.REWARDS / f"{level}.json").read_text()), **changed})

    assert best("Drive") == pytest.approx(1.8) and best("Wall") == pytest.approx(2.1)
    assert best("Ceiling") == pytest.approx(2.1), "with turning over below the ceiling and holding on to it"
    assert best("Hole") == pytest.approx(1.9), "with the hole"
    assert best("Zigzag") == pytest.approx(1.9) and best("Loop") == pytest.approx(2.0), "several goals share the pay"
    assert best("Drive", approach=0.5) is None and not plots.most_possible({})


def test_the_outline_of_a_car_in_the_hole():
    level, on_its_side = plots.outline(0, 5, 0), plots.outline(0, 5, 90)
    assert np.ptp(level, axis=0) == pytest.approx([1.86, 0.96]) and level.mean(axis=0) == pytest.approx([0, 5.21])
    assert np.ptp(on_its_side, axis=0) == pytest.approx([0.96, 1.86])
    assert on_its_side.mean(axis=0) == pytest.approx([-0.21, 5]), "its right side up, so its roof points to the left"


@pytest.mark.parametrize("rolls", (False, True))
def test_which_part_of_the_way_over_a_wall_is_learnt_first(folder, rolls):
    run, dice = invent("wall", level="Roll" if rolls else "Wall"), np.random.default_rng(0)
    steps, rows = [0, 1_000_000, 3_000_000], []
    for step in steps:
        z = dice.uniform(-20, 20, 400)
        rows.append(pd.DataFrame({"step": step, "tier": "easy", "start_x": 0.0, "start_y": 0.42 + 2 * dice.random(400), "start_z": z, "goal_x": 0.0, "goal_z": 20.0,
                                  "outcome": np.where(z > 15 - step / 8e4, "success", "crash"), **({"start_rolled": np.clip(36 * (z + 5), 0, 360)} if rolls else {})}))
    pd.concat(rows).to_csv(run.data / "eval_practice.csv", index=False)
    pd.DataFrame({"step": np.repeat(steps, 10), "tier": "easy", "outcome": ["timeout"] * 20 + ["success"] * 10}).to_csv(run.data / "eval_checkpoints.csv", index=False)
    assert plots.draw_all(run.id, ["learnt_backwards", "trajectories"]) == []
    table = pd.read_csv(run.plots / "learnt_backwards.csv").pivot(index="part", columns="step", values="success")
    assert table.shape == (5, 3) and drawn(run, "trajectories")
    first, last = ("Climbing, before the roll", "Behind the wall, roll done") if rolls else ("Climbing, before the wall", "Near the goal")
    assert table.loc[first, 0] == 0 and table.loc[last, 0] > table.loc[first, 1_000_000] and (table[3_000_000] > 0.9).all()


def test_a_run_that_never_succeeds_still_gives_its_graphs(folder):
    run = invent("bad", learns=False)
    skipped = plots.draw_all(run.id)
    assert {name for name, _ in skipped} == {"landing_scatter", "time_to_goal", "landing_quality"}, "only what describes successes may be missing"
    assert [name for name in SPEC if name not in ("landing_scatter", "time_to_goal", "landing_quality") and not drawn(run, name)] == []


def test_a_run_that_is_still_going_has_a_live_picture_and_a_line(folder):
    run = invent("live", summaries=3)
    (run.data / "eval_summary.csv").unlink()
    r = plots.Results(run.id)
    plots.dashboard(r, "live")
    assert drawn(run, "live")
    text = line(r)
    for word in ("steps", "min", "steps/s", "reward", "success", "entropy", "KL", "expl. var."):
        assert word in text


def invent_tries(run):
    """Cars that manage the roll from ever further back, and at the same time stop trying it from ever further on."""
    turned, rows = np.concatenate([np.zeros(100), np.linspace(1, 359, 800), np.full(100, 360.0)]), []
    for step in (0, 1_600_000, 3_200_000):
        tries, parks = turned > 30 + step / 5e4, turned > 180 - step / 4e4
        rows.append(pd.DataFrame({"step": step, "tier": "easy", "start_rolled": turned, "outcome": np.select([parks, tries], ["success", "crash"], "timeout"), "rolled": np.where(parks, 360, 0)}))
    pd.concat(rows).to_csv(run.data / "eval_tries.csv", index=False)


def test_where_the_cars_try_the_roll_and_where_they_manage_it(folder):
    run = invent("rolls", level="Roll")
    invent_tries(run)
    assert plots.draw_all(run.id, ["roll_fronts"]) == [] and drawn(run, "roll_fronts")
    table = pd.read_csv(run.plots / "roll_fronts.csv").pivot(index="turned", columns="step")
    assert table["episodes"].to_numpy().sum() == 3 * 900, "with the roll done there is nothing left to try"
    assert table["tries"].loc["45 to 60°"].tolist() == [1, 0, 0] and table["parks"].loc["105 to 120°"].tolist() == [0, 0, 1]
    assert (table["tries"].loc["climbing, not begun"] == 0).all() and (table["tries"] >= table["parks"]).all(axis=None)


def test_graphs_that_compare_runs(folder):
    for i, name in enumerate(("a", "b", "c")):
        invent(name, seed=i + 1)
    invent("cheat", learns=False)
    invent("next", level="Wall")
    runs = {n: plots.Results(n) for n in ("a", "b", "c", "cheat", "next")}
    plots_project.level_comparison({n: runs[n] for n in ("a", "next")})
    plots_project.seed_comparison({n: runs[n] for n in ("a", "b", "c")})
    plots_project.learning_curves({n: runs[n] for n in ("a", "b", "cheat", "next")})
    curves = pd.read_csv(plots_project.Project.run.plots / "learning_curves.csv")
    assert curves.groupby("level")["run"].unique().map(list).to_dict() == {"Drive": ["a", "b", "cheat"], "Wall": ["next"]} and (curves["episodes"] == 100).all(), "one of them never learns, which must not matter"
    plots_project.one_brain_for_all({**{n: runs[n] for n in ("a", "next")}, "course": plots.Results(invent_course("course").id)})
    beside = pd.read_csv(plots_project.Project.run.plots / "one_brain_for_all.csv")
    assert beside.groupby("level")["run"].agg(list).to_dict() == {"Drive": ["a", "course"], "Wall": ["next", "course"], COURSE: ["course"]}
    assert beside["p"].notna().tolist() == [False, True, False, True, False] and beside["p"].dropna().between(0, 1).all() and (beside["episodes"] == 500).all()
    pairs = {n: plots.Results(invent(n, learns=n != "cheat4", **w).id) for n, w in (("honest4", {"progress": 2.0}), ("cheat4", {"progress": 0.0, "approach": 2.0}), ("cheat1", {"progress": 0.0, "approach": 0.4}))}
    plots_project.ablation_reward({"a": runs["a"], **pairs})
    drawn_data = pd.read_csv(plots_project.Project.run.plots / "ablation_reward.csv").drop_duplicates("run").set_index("run")["label"]
    assert drawn_data.str.split(":").str[0].to_dict() == {"a": "signed progress", "cheat1": "approach only", "honest4": "signed progress", "cheat4": "approach only"}
    plots_project.transfer_benefit({"from Drive": runs["next"], "from scratch": runs["b"]})
    plots_project.ablation_controls({"0 = half power": runs["cheat"], "0 = off": runs["a"]})
    plots_project.ablation_centre({"any place": runs["b"], "the middle": runs["a"]})
    rolls = [invent(name, level="Roll") for name in ("dear", "cheap")]
    for run in rolls:
        invent_tries(run)
    plots_project.ablation_failure({f"a crash is {run.id}": plots.Results(run.id) for run in rolls})
    for run, knows in zip(rolls, (0.1, 1.0)):
        cars = pd.DataFrame({"car": np.repeat(["has not rolled", "has rolled"], 50), "worth": np.repeat([-0.2, 1.2], 50), "step": 5_600_000})
        cars.assign(critic=0.5 + knows * (cars["worth"] - 0.5)).to_csv(run.data / "critic.csv", index=False)
    plots_project.ablation_roll_seen({run.id: plots.Results(run.id) for run in rolls})
    brains = {"Drive": "a", "Wall": "next", "Roll": "dear"}
    for run_id, parent in (("next", "a"), ("dear", "next")):
        meta = Run(run_id).meta
        meta.write_text(json.dumps({**json.loads(meta.read_text()), "parent_run": parent}))
    assert plots_project.origins(brains) == "Wall's from Drive's, Roll's from Wall's"
    table = pd.DataFrame([{"brain": b, "tested_on": t, "rate": 0.9 if b == t else 0.4, "episodes": 100, "run": run_id} for b, run_id in brains.items() for t in brains])
    data = plots_project.Project.run.data
    data.mkdir(parents=True)
    table.to_csv(data / "retention.csv", index=False)
    plots_project.retention_matrix({})
    assert [n for n in plots_project.GRAPHS if not drawn(plots_project.Project.run, n)] == []


def test_a_comparison_is_drawn_once_its_runs_have_been_tested(folder, monkeypatch):
    monkeypatch.setattr(plots_project.Project, "run", Run("project"))
    assert set(plots_project.RUNS) == set(plots_project.GRAPHS) and plots_project.possible() == []

    def tested(*run_ids):
        for run_id in run_ids:
            Run(run_id).data.mkdir(parents=True)
            (Run(run_id).data / "eval_summary.csv").touch()
    tested("Drive_s1", "Wall_s1")
    assert plots_project.possible() == ["level_comparison", "learning_curves"] and plots_project.tested("level_comparison") == ["Drive_s1", "Wall_s1"]
    assert plots_project.tested("transfer_benefit") == [], "one that started from scratch is missing"
    tested("Wall_s1_scratch", "Drive_s2")
    Run("project").data.mkdir(parents=True)
    (Run("project").data / "retention.csv").touch()
    assert set(plots_project.possible()) == {"level_comparison", "learning_curves", "transfer_benefit", "seed_comparison", "retention_matrix"}


# ---- alerts

def change(run: Run, stat: str, values) -> Training:
    path = run.data / "training_stats.csv"
    table = pd.read_csv(path)
    mask = table["stat"] == stat
    table.loc[mask, "mean"] = np.resize(np.asarray(values, dtype=float), mask.sum())
    table.to_csv(path, index=False)
    return Training(run)


def names(alerts) -> dict[str, bool]:
    return {a.name: a.serious for a in alerts}


def test_a_healthy_run_raises_no_alert():
    run = invent("healthy")
    assert names(training_alerts(Training(run))) == {}
    assert names(system_alerts(pd.read_csv(run.data / "system.csv"), 0.2, 4, 4)) == {}


def test_alerts_about_the_training():
    n = 60
    assert names(training_alerts(change(invent("nan"), "Losses/Value Loss", [0.1] * (n - 1) + [np.nan]))) == {"not a number": True}
    assert names(training_alerts(change(invent("inf"), "Losses/Value Loss", [0.1] * (n - 1) + [np.inf]))) == {"not a number": True}
    assert names(training_alerts(change(invent("kl"), "Diagnostics/Approx KL", [0.08]))) == {"KL": False}
    assert names(training_alerts(change(invent("once"), "Diagnostics/Approx KL", [0.01] * (n - 1) + [0.3]))) == {}, "one jump is not repeatedly"
    assert names(training_alerts(change(invent("frozen", learns=False), "Policy/Entropy", [-1.5]))) == {"entropy collapse": False}
    assert names(training_alerts(change(invent("cheating", learns=False), "Environment/Cumulative Reward", np.linspace(-1, 1, n)))) == {"reward without success": False}


def test_reward_without_success_needs_a_clear_rise():
    noise = pd.Series(np.random.default_rng(0).normal(0, 0.1, 40))
    never = pd.Series(np.zeros(40))
    assert reward_without_success(noise, never) == ""
    assert reward_without_success(noise + np.linspace(0, 2, 40), never) != ""
    assert reward_without_success(noise + np.linspace(0, 2, 40), pd.Series(np.linspace(0, 0.9, 40))) == ""
    assert reward_without_success(pd.Series([1.0]), pd.Series([0.0])) == "", "too little to judge"


def test_alerts_about_the_mac():
    s = pd.read_csv(invent("mac").data / "system.csv")
    assert names(system_alerts(s, 6.0, 4, 4)) == {"stalled": True}
    assert names(system_alerts(s, 0.1, 3, 4)) == {"Unity gone": False}
    assert names(system_alerts(s.assign(run_memory_gb=19.0), 0.1, 4, 4)) == {"memory": True}
    assert names(system_alerts(s.assign(swap_gb=np.linspace(0, 2, len(s))), 0.1, 4, 4)) == {"swap": False}
    assert names(system_alerts(s.assign(swap_gb=np.linspace(0, 6, len(s))), 0.1, 4, 4)) == {"swap": True}
    longer = pd.concat([s, s.assign(minutes=s["minutes"] + 10), s.assign(minutes=s["minutes"] + 20)], ignore_index=True)
    settled = longer.assign(swap_gb=np.minimum(2.0, longer["minutes"] / 5))
    assert names(system_alerts(settled, 0.1, 4, 4)) == {}, "swap that has stopped growing"


def test_the_showcase_takes_the_untrained_the_last_and_some_between():
    from rocketcar.showcase import choose
    saved = pd.DataFrame({"file": [f"{i}.onnx" for i in range(18)], "steps": range(18), "minutes": [0.6 * i for i in range(18)]})
    assert choose(saved)["steps"].tolist() == [0, 2, 3, 8, 17]
    assert choose(saved.head(1))["steps"].tolist() == [0]
    long = saved.assign(minutes=3.0 * saved["minutes"])
    assert choose(long)["steps"].tolist() == [0, 3, 6, 11, 17], "0, 5, 10 and 20 minutes, and the end"
    sudden = pd.Series(np.repeat([0.0, 0.3, 0.6, 1.0], [8, 1, 1, 8]))
    assert choose(long, sudden)["steps"].tolist() == [0, 3, 6, 9, 11, 17], "and the one that was half-way there"
    assert choose(long, pd.Series(np.linspace(0, 1, 18)))["steps"].tolist() == [0, 3, 6, 11, 17], "some of these are on their way already"
    assert choose(long, 0.0 * sudden)["steps"].tolist() == [0, 3, 6, 11, 17]


def test_a_roll_is_shown_from_level_to_level():
    from rocketcar.sequence import turns
    turned = np.concatenate([np.zeros(10), np.linspace(0, 360, 37), np.full(20, 360.0)])              # 10 degrees a frame, from frame 10 on
    shown = turns(turned)
    assert np.allclose(turned[shown], np.arange(0, 361, 45), atol=5)
    assert shown[0] == 10 and shown[-1] == 46, "the last level frame before it and the first one after it"
    there_and_back = np.concatenate([np.linspace(0, 180, 19), np.full(50, 180.0), np.linspace(180, 0, 19)])      # to the ceiling and down again
    assert np.allclose(turned_over := there_and_back[turns(there_and_back)], [0, 45, 90, 135, 180, 135, 90, 45, 0], atol=5), turned_over
    assert turns(np.array([0, 5, 30, 60, 30, 0.0])) == [], "a car that only leans does not turn over"


def test_one_drive_in_one_picture(folder, monkeypatch):
    """The app's pictures are invented: a red car flies over a grey floor and casts a shadow on it."""
    from PIL import Image
    from rocketcar import film, sequence
    monkeypatch.setattr(sequence, "WIDTH", 960)
    run = invent("drive", level="Roll")
    run.models.mkdir(parents=True, exist_ok=True)
    (run.models / "brains.json").write_text(json.dumps({"brains": [{"file": "0.onnx", "steps": 0, "minutes": 0.0}, {"file": "1.onnx", "steps": 100, "minutes": 10.0}]}))
    monkeypatch.setattr(type(run), "check_fit", lambda self: None)
    seeds = []

    def record(run, brain, level, place, seconds, waves, *options, seed, fps):
        assert brain["steps"] == 100, "the last brain"
        seeds.append(seed)
        place.mkdir(parents=True)
        files, rows = [], []
        for i in range(100):
            picture = np.full((540, 960, 3), 150, np.uint8)
            x, y = 80 + 8 * i, 200
            picture[y - 10:y + 10, x - 25:x + 25] = (200, 30, 40)
            picture[420:426, x - 25:x + 25] = 90
            left = 60 if i < 40 else 640                                                        # the goal's ring, first under the start, then under the end of the way
            picture[185:215, left:left + 170] = np.where(picture[185:215, left:left + 170] == 150, (30, 150, 110), picture[185:215, left:left + 170])
            files.append(place / f"{i:05}.jpg")
            Image.fromarray(picture).save(files[-1], quality=95)
            rows.append({"steps": 100, "seconds": (i + 1) / fps, "reached": int(i >= 80 and len(seeds) == 2), "first_roll": (max(0, i - 30) * 12 + 180) % 360 - 180 if i < 60 else 0.0, "first_x": x / 960, "first_y": y / 540})
        return files, rows

    monkeypatch.setattr(film, "record", record)
    sequence.draw("drive")
    table = pd.read_csv(run.plots / "sequence.csv")
    assert seeds == [sequence.SEED, sequence.SEED + 1] and (table["seed"] == seeds[1]).all(), "the first drive failed, so the second is shown"
    placed = np.sort(table.query("shown == 'in the picture'")["x_in_picture"]) * 960
    assert len(placed) >= 8 and np.diff(placed).min() > 50, "the cars, 50 pixels long, do not cover each other"
    assert placed.max() == 80 + 8 * 80, "and the last one has parked"
    assert np.diff(placed).max() < 100 and placed.min() < 160, "a goal marker that jumps in the middle of the drive hides no car"
    close = table.query("shown == 'close up'")
    assert np.allclose(close["turned"], np.arange(0, 361, 45), atol=6.1)
    assert (run.plots / "sequence.png").exists() and (run.plots / "sequence.pdf").exists()


def test_one_drive_over_the_course_shows_every_obstacle_in_order(folder, monkeypatch):
    from PIL import Image
    from rocketcar import film, sequence
    run = invent_course("drive")
    monkeypatch.setattr(type(run), "check_fit", lambda self: None)

    def record(run, brain, level, place, seconds, waves, *options, seed, fps):
        assert level == COURSE and seconds > 60 and "Chase" in options
        place.mkdir(parents=True)
        files = [place / f"{i:05}.jpg" for i in range(180)]
        for file in files:
            Image.fromarray(np.full((54, 96, 3), 150, np.uint8)).save(file)
        return files, [{"steps": 100, "seconds": (i + 1) / fps, "reached": int(i >= 160), "first_stage": min(16, i // 10)} for i in range(180)]

    monkeypatch.setattr(film, "record", record)
    sequence.draw("drive")
    table = pd.read_csv(run.plots / "sequence.csv")
    assert table["shown"].tolist() == list(COURSE_PARTS) and table["first_stage"].tolist() == [2, 4, 8, 12, 13, 14, 15, 16]
    assert table["seconds"].is_monotonic_increasing and table["seconds"].iloc[-1] == 161 / 25, "the last picture is of the parked car"


def test_a_car_in_front_of_a_goal_marker_is_found_whole():
    from rocketcar.sequence import where_the_car_is, without_marker
    scene = np.full((100, 300, 3), 150, np.uint8)
    marked, car = scene.copy(), scene.copy()
    marked[10:90, 148:152] = (30, 150, 110)                     # the beam stands there for most of the drive, and then it is gone
    car[40:60, 120:180] = (200, 30, 40)
    empty = without_marker(marked)
    assert (empty == scene).all()
    assert not where_the_car_is(scene, empty).any() and not where_the_car_is(marked, empty).any()
    assert where_the_car_is(car, empty)[41:59, 121:179].all()


def test_the_empty_scene_has_neither_cars_nor_markers(tmp_path):
    """A third of the time a marker stands there, then the car stops in front of it, then both are gone."""
    from PIL import Image
    from rocketcar.sequence import empty_scene
    files = []
    for i in range(9):
        picture = np.full((100, 300, 3), 150, np.uint8)
        if i < 5:
            picture[10:90, 148:152] = (30, 150, 110)
        if 3 <= i < 7:
            picture[40:60, 120:180] = (200, 30, 40)
        files.append(tmp_path / f"{i}.png")
        Image.fromarray(picture).save(files[-1])
    assert (empty_scene(files) == 150).all()


def test_a_label_stands_where_it_covers_nothing():
    from rocketcar.sequence import beside
    taken = np.zeros((200, 200), bool)
    taken[90:110, 70:130] = True                                # the car
    assert beside(100, 90, 109, 30, (20, 10), taken) == (100, 80)
    taken[60:90] = True
    assert beside(100, 90, 109, 30, (20, 10), taken) == (100, 119)
    taken[110:140] = True
    assert beside(100, 90, 109, 30, (20, 10), taken) == (60, 99)


def test_a_brain_from_another_level_is_not_called_untrained(folder):
    from rocketcar.crowd_pictures import age
    first, second = invent("first"), invent("second", level="Wall")
    second.meta.write_text(json.dumps({**json.loads(second.meta.read_text()), "parent_run": "first"}))
    assert (first.starts_from, second.starts_from) == (None, "Drive")
    assert json.loads(second.listing([]))["starts_from"] == "Drive"
    assert (age(0, first.starts_from), age(0, second.starts_from), age(1, second.starts_from), age(0.5)) == ("Untrained", "Drive's brain, before training", "After 1 minute", "After 30 seconds")
    first.meta.write_text(json.dumps({**json.loads(first.meta.read_text()), "level": "All", "levels": ["Drive", "Wall"]}))
    assert second.starts_from == "all levels" and age(0, second.starts_from) == "All levels' brain, before training"


def test_the_crowd_sheet_tells_the_counts_and_picks_four_brains(folder, monkeypatch):
    """The pictures come from the app's window, so here they are invented."""
    from rocketcar import crowd_pictures
    run = invent("crowd")
    run.models.mkdir(parents=True, exist_ok=True)
    (run.models / "brains.json").write_text(json.dumps({"brains": [{"file": f"{i}.onnx", "steps": 100 * i, "minutes": 0.6 * i} for i in range(18)]}))

    def photograph(run, chosen, level, place):
        assert level == "Drive" and chosen["steps"].iloc[0] == 0 and chosen["steps"].iloc[-1] == 1700
        rows = []
        for moment in crowd_pictures.MOMENTS:
            for brain in chosen.to_dict("records"):
                picture = place / f"{brain['steps']}_{moment}.png"
                plt.imsave(picture, np.full((90, 160, 3), 0.8))
                rows.append({"steps": brain["steps"], "minutes": brain["minutes"], "age": crowd_pictures.age(brain["minutes"]), "seconds_after_start": moment, "picture": picture, "reached": 40, "failed": 5, "cars": 60, "wave": 1})
        return pd.DataFrame(rows)

    monkeypatch.setattr(crowd_pictures, "pictures", photograph)
    sheet = crowd_pictures.draw("crowd")
    table = pd.read_csv(sheet.with_suffix(".csv"))
    assert sheet.stat().st_size > 20_000 and len(table) == 2 * 4 and "picture" not in table


def test_a_break_is_no_training_time_and_lost_steps_are_left_out(folder):
    """Cut off at step 2.0M, ten hours of nothing, then on from the brain that was saved at 1.8M."""
    run = invent("resumed")
    record = json.loads(run.meta.read_text())
    stopped, resumed, from_step = 1400.0, 1400.0 + 36000.0, 1_800_000
    run.meta.write_text(json.dumps({**record, "breaks": [{"stopped": stopped, "resumed": resumed, "from_step": from_step}]}))
    for name in ("training_stats", "updates"):
        rows = pd.read_csv(run.data / f"{name}.csv")
        old, new = rows[rows["time"] <= stopped], rows[rows["step"] > from_step].copy()
        new["time"] += resumed - 1360.0            # the time at which the saved brain was reached
        if name == "training_stats":
            new["mean"] += 100.0
        pd.concat([old, new]).to_csv(run.data / f"{name}.csv", index=False)

    t = Training(run)
    assert len(t) == 60 and t.minutes.is_monotonic_increasing
    assert t.minutes[from_step] == pytest.approx(6.0) and t.minutes[from_step + 50_000] == pytest.approx((400 + 10) / 60) and t.minutes.iloc[-1] == pytest.approx((400 + 240) / 60)
    reward = t.get("Environment/Cumulative Reward")
    assert (reward[reward.index > from_step] > 50).all() and (reward[reward.index <= from_step] < 50).all(), "the steps that were lost must give way to the repeated ones"
    pace = plots.speeds(plots.Results("resumed"))
    assert pace["step"].is_monotonic_increasing and (pace["raw"] > 0).all() and pace["smoothed"].min() > 0.5 * pace["smoothed"].median()


def test_brains_from_before_a_change_of_the_controls_are_refused(folder):
    from rocketcar import crowd_pictures
    from rocketcar.train import train
    run = invent("old")            # says nothing about its controls, like all runs before they were numbered
    for use in (run.check_fit, lambda: crowd_pictures.pictures(run, None, "Drive", folder), lambda: train({}, Run("child"), 1, parent="old")):
        with pytest.raises(ValueError, match="do not fit"):
            use()
    assert not Run("child").folder.exists()
    run.meta.write_text(json.dumps({**json.loads(run.meta.read_text()), "controls": paths.CONTROLS}))
    run.check_fit()


def test_brains_that_could_not_see_their_roll_are_refused(folder):
    run = invent("blind", level="Roll")
    meta = {**json.loads(run.meta.read_text()), "controls": paths.CONTROLS}
    run.meta.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="version 1 of the car's senses"):
        run.check_fit()
    run.meta.write_text(json.dumps({**meta, "senses": 2}))
    run.check_fit()
    assert f"public const int Version = {paths.CONTROLS};" in (paths.ROOT / "unity/Assets/Scripts/Car/CarCommand.cs").read_text(), "both sides must count the same"

