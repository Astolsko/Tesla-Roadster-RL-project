# Training the brains yourself

The trained brains are not part of this repository, only everything that is needed to make them. On a Mac mini M4 the first one takes ten minutes, the whole way to the full course 12 to 13 hours of computing. Do the [installation](installation.md) first.

- [Your first brain, in ten minutes](#your-first-brain-in-ten-minutes)
- [Watching it learn](#watching-it-learn)
- [The whole way to the full course](#the-whole-way-to-the-full-course)
- [Looking at the result](#looking-at-the-result)
- [What a run leaves behind](#what-a-run-leaves-behind)
- [Trying your own ideas](#trying-your-own-ideas)
- [If it does not learn](#if-it-does-not-learn)

## Your first brain, in ten minutes

```bash
make train RUN=Drive_s1
```

This starts 200 cars in four copies of the app, without windows and about three times faster than real time, and lets PPO learn from them: more than a hundred hours of driving in ten minutes. `Drive_s1` is a name that you choose: level and seed is a good habit. The terminal stays quiet until the run is done, unless something goes wrong. Then:

```bash
make eval RUN=Drive_s1
```

tests every saved brain on starts that training never used, and the final one on 500 of each difficulty. Expect about 100% on all three. When these commands were tried in a fresh copy of the repository, the brain parked from 500 of 500 starts on each; [the three published runs](levels/drive.md) managed at least 498. Then put it into the app and watch it:

```bash
make showcase RUN=Drive_s1
make build
make play
```

Press **1** for the level and **M** for sixty cars. With **[** and **]** you change to a brain with less or more training, down to the untrained one. **G** makes a car follow your mouse.

## Watching it learn

While a training runs, in a second terminal:

| Command | What it shows |
|---|---|
| `make watch RUN=<run>` | sixty cars with the newest brain. It takes up every new one by itself |
| `make tensorboard` | the live curves of all runs at http://localhost:6006 |
| `make monitor` | TensorBoard, a line of numbers every two minutes, and a picture that is redrawn just as often |

Ctrl-C stops a training. `make resume RUN=<run>` goes on with it later, from the last saved brain and with the settings it had.

What to expect of Drive: at first the cars drive off the edge, then they stand about and wait, and from about 1.5M steps on they park. Then the difficulty rises.

## The whole way to the full course

Every level starts from a brain that already knows something useful:

```mermaid
flowchart LR
  Drive --> Zigzag
  Drive --> Loop[Ramp and loop]
  Drive --> Wall[Wall jump]
  Wall --> Roll[Barrel roll]
  Wall --> CarPark[Car park]
  Roll --> Ceiling
  Roll --> Hole
  Hole --> Slot
  Slot --> Traffic
  Drive & Zigzag & Loop & Wall & Roll & Ceiling & Hole & Slot & CarPark & Traffic -.teach.-> Taught[One brain for<br>all levels]
  Taught --> Course[Full course]
```

| Step | Level | Command | Steps | Minutes here |
|---|---|---|---|---|
| 1 | [Drive](levels/drive.md) | `make train RUN=Drive_s1` | 6.4M | 10 |
| 2 | [Zigzag](levels/zigzag.md) | `make train RUN=Zigzag_s1 CONFIG=configs/Zigzag.yaml PARENT=Drive_s1` | 19.2M | 37 |
| 3 | [Ramp and loop](levels/loop.md) | `make train RUN=Loop_s1 CONFIG=configs/Loop.yaml PARENT=Drive_s1` | 19.2M | 47 |
| 4 | [Wall jump](levels/wall.md) | `make train RUN=Wall_s1 CONFIG=configs/Wall.yaml PARENT=Drive_s1` | 19.2M | 56 |
| 5 | [Barrel roll](levels/roll.md) | `make train RUN=Roll_s1 CONFIG=configs/Roll.yaml PARENT=Wall_s1 ARGS='--reward crash=-0.2 flipped=-0.2'` | 28.8M | 73 |
| 6 | [Ceiling](levels/ceiling.md) | `make train RUN=Ceiling_s1 CONFIG=configs/Ceiling.yaml PARENT=Roll_s1` | 40.0M | 108 |
| 7 | [Hole](levels/hole.md) | `make train RUN=Hole_s1 CONFIG=configs/Hole.yaml PARENT=Roll_s1` | 19.2M | 45 |
| 8 | [Slot](levels/slot.md) | `make train RUN=Slot_s1 CONFIG=configs/Slot.yaml PARENT=Hole_s1` | 40.0M | 87 |
| 9 | [Car park](levels/car-park.md) | `make train RUN=CarPark_s1 CONFIG=configs/CarPark.yaml PARENT=Wall_s1` | 19.2M | 58 |
| 10 | [Traffic](levels/traffic.md) | `make train RUN=Traffic_s1 CONFIG=configs/Traffic.yaml PARENT=Slot_s1` | 19.2M | 62 |
| 11 | [One brain for all levels](levels/course.md#one-brain-for-everything) | `make teach RUN=Taught_s1` | 6.0M | 25 |
| 12 | [Full course](levels/course.md) | `make train RUN=Course_s1 CONFIG=configs/Course.yaml PARENT=Taught_s1` | 90.0M | 153 |

The minutes are those of a Mac mini M4. Most of these runs had a second one beside them, which slows both down: two side by side do about a fifth more in all than one alone. Do not start more than two.

On another Mac other settings may be faster. `make bench` tries 19 of them in 13 minutes, with nothing else running. Then put the best number of processes (`num_envs`) and of cars in each (`cars`) into `configs/<level>.yaml`.

After each one run `make eval RUN=<run>`, and look at the success on hard before you build on it: 90% for Drive, 80% for the others. Keep the names, because `make teach` looks for them (or tell it yours with `TEACHERS='Drive=my_drive Zigzag=...'`).

To let it run overnight, chain them. This does steps 1 to 5:

```bash
make train RUN=Drive_s1 &&
make train RUN=Zigzag_s1 CONFIG=configs/Zigzag.yaml PARENT=Drive_s1 &&
make train RUN=Loop_s1 CONFIG=configs/Loop.yaml PARENT=Drive_s1 &&
make train RUN=Wall_s1 CONFIG=configs/Wall.yaml PARENT=Drive_s1 &&
make train RUN=Roll_s1 CONFIG=configs/Roll.yaml PARENT=Wall_s1 ARGS='--reward crash=-0.2 flipped=-0.2'
```

A run is not a copy of the published one, even with the same seed: four apps and the trainer work side by side, and their timing is never quite the same. Expect results like these, not exactly these. Only Drive was trained with several seeds.

## Looking at the result

| Command | What you get |
|---|---|
| `make eval RUN=<run>` | the test on starts that training never used, one to two minutes; eight for the course |
| `make plots RUN=<run>` | about twenty graphs, as PNG and PDF, each with the numbers it shows as CSV |
| `make video RUN=<run>` | a film: sixty cars with brains from untrained to final, then a few cars up close |
| `make crowd RUN=<run>` | the same as one picture |
| `make sequence RUN=<run>` | one whole drive in one picture |
| `make page RUN=<run>` | one page with everything about the run and a sentence on how to read each graph: `artifacts/<run>/README.md` |
| `make compare` | graphs that compare runs with each other: the levels and their learning curves, three seeds, the experiments with rewards |
| `make retention` | what every brain can still do on all the other levels |

`make eval` has a few closer looks, for finding out why something fails:

| `ARGS=` | |
|---|---|
| `'--only noise'` | the same starts, but with the randomness of training. Much better than the plain test? Then the noise hides a mistake |
| `'--only practice'` | from where on the way does each brain get to the end? Shows learning long before the usual starts succeed |
| `'--only more'` | ten times as many starts, to find rare failures |
| `'--only tries'` | on the barrel roll: from which part of the roll do the cars still try to finish it? |
| `'--only zigzag'` | on the course: the paths of 1,500 cars between the pillars |

## What a run leaves behind

| | |
|---|---|
| `artifacts/<run>/models/RocketCar.onnx` | **the trained brain**, and beside it the ones saved on the way |
| `artifacts/<run>/meta.json`, `config.yaml`, `rewards.json` | exactly how it was trained |
| `artifacts/<run>/data/` | every number that was logged or measured |
| `artifacts/<run>/plots/`, `videos/` | graphs and films |
| `artifacts/<run>/alerts.log` | warnings, if there were any |
| `checkpoints/<run>/` | what ML-Agents needs to go on, or to start another run from this one |
| `builds/kept/` | the app as it was when the run started, so that old brains are always tested in the physics they learnt |

Git ignores all of these folders. `make page RUN=<run> ARGS=--publish` copies the graphs and the film to `results/runs/<run>/`, which git keeps. A published run of the same name is replaced.

## Trying your own ideas

One change per run, and a new name for each. Settings are in `configs/<level>.yaml`, reward weights in `configs/rewards/<level>.json`. For an experiment you need not edit either:

```bash
make train RUN=Drive_s1_dearcrash ARGS='--reward crash=-1.0'
make train RUN=Drive_s1_short ARGS='--set behaviors.RocketCar.max_steps=2e6'
make train RUN=Drive_s2 SEED=2
```

A misspelt name is an error. `MINUTES=60` sets a time limit; 180 is the most a run may take. Set `max_steps` to what the time allows, because the learning rate falls towards it.

Before you change a reward, three questions save a lot of time:

1. **What does it make cheapest?** If crashing costs less than waiting, the car will crash on purpose.
2. **What does cheating pay?** After discounting: what comes 8 seconds later counts half.
3. **Does luck ever find success?** `make luck LEVEL=<level>` measures it. No reward can teach what never happens.

To add a level of your own, see [the code](code.md#adding-a-level).

## If it does not learn

Look in this order. It is tempting to begin at the end.

1. **Can it be done at all?** Watch the scripted pilot (**N** in the app).
2. **What do the cars do?** `make watch` or `make video`. A minute of looking beats an hour of curves.
3. **What are they paid for?** The graph `reward_components`.
4. **How do the episodes end?** The graph `outcomes_stacked`.
5. **Can the brain see what decides about success?** The barrel roll [failed four times](levels/roll.md#why-four-attempts-failed) because it could not.
6. **Is the training healthy?** The graph `ppo_health`. The alert "reward without success" means that the car has found something else that pays.
7. Only then the settings of PPO.

And be patient. On the [loop](levels/loop.md), the [ceiling](levels/ceiling.md) and the [course](levels/course.md) nothing at all showed on the usual starts for a third to a half of the training, while `make eval RUN=<run> ARGS='--only practice'` showed progress all the time.
