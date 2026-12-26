# Rocket car

**A car with five rockets learnt to drive and fly by trial and error**: between pillars, round a loop, over a wall with a barrel roll, upside down along a ceiling, through a hole, on its side through a slot narrower than the car, and into the only free bay of a car park. In the end one small neural network drives a course with seven of these obstacles in a row.

[![Round the loop, over the wall, a barrel roll, along the ceiling, through the slot and over a truck](docs/media/preview.webp)](docs/media/rocket-car.mp4)

[The whole film](docs/media/rocket-car.mp4) shows every level and then the full course, two minutes in all. GitHub does not play it here but offers it as a download (9 MB).

The world is a physics simulation in Unity. The learning is PPO, with Unity ML-Agents and PyTorch. Everything ran on one Mac mini M4, on the processor alone: the first level takes ten minutes to learn, the whole way to the full course about 13 hours. **The final brain gets through the course in 493 of 500 (98.6%, 97.1 to 99.3%) drives**, from starts it had never seen.

- [What it learnt](#what-it-learnt)
- [How it works](#how-it-works)
- [Results in detail](#results-in-detail)
- [What went wrong](#what-went-wrong)
- [Install it](#install-it)
- [Train your own brain](#train-your-own-brain)
- [What is where](#what-is-where)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## What it learnt

Success means standing in the goal: slow, upright and on its wheels, for a whole second. Every brain was tested on 500 starts that its training had never used, on the hardest difficulty. The interval says how far the true rate may be from the measured one (95%, Wilson).

| | Level | What the car has to do | Success | Interval | Learnt in |
|---|---|---|---|---|---|
| **Drive** | [Drive](docs/levels/drive.md) | stop inside a ring | 500 of 500 | 99.2 to 100.0% | 10 min |
| | [Zigzag](docs/levels/zigzag.md) | get through four rows of pillars | 486 of 500 | 95.4 to 98.3% | 37 min |
| | [Ramp and loop](docs/levels/loop.md) | drive all the way round a loop 15 m high | 500 of 500 | 99.2 to 100.0% | 47 min |
| **Jump** | [Wall jump](docs/levels/wall.md) | fly over a wall 4 m high and stop behind it | 497 of 500 | 98.3 to 99.8% | 56 min |
| | [Barrel roll](docs/levels/roll.md) | the same, with a full roll in the air | 500 of 500 | 99.2 to 100.0% | 73 min |
| **Fly** | [Ceiling](docs/levels/ceiling.md) | stick to a ceiling 12 m up, upside down, and land again | 500 of 500 | 99.2 to 100.0% | 108 min |
| | [Hole](docs/levels/hole.md) | fly through a hole in a wall | 500 of 500 | 99.2 to 100.0% | 45 min |
| | [Slot](docs/levels/slot.md) | slip on its side through a slot narrower than the car | 500 of 500 | 99.2 to 100.0% | 87 min |
| **Land** | [Car park](docs/levels/car-park.md) | fly over parked cars into the only free bay | 479 of 500 | 93.7 to 97.2% | 58 min |
| | [Traffic](docs/levels/traffic.md) | fly over a moving truck, clear of a bus, and stop ahead of it | 500 of 500 | 99.2 to 100.0% | 62 min |
| **Everything** | [Full course](docs/levels/course.md) | seven of these obstacles in one drive | 493 of 500 | 97.1 to 99.3% | 153 min |

One drive over the full course in one picture. On average it takes 27.9 seconds:

![One drive over the full course in one picture](results/runs/Course_s1/sequence.png)

The same brain still passes all ten small levels as well ([figure 2](#one-brain-instead-of-ten)).

## How it works

- **The car** has a rocket under each corner, which together lift 1.8 times its weight, and one at the back. There is none on its roof, so upside down nothing holds it up. Its wheels stick to walls and ceilings.
- **The brain** gets 89 numbers about 17 times a second: speed, tilt, spin, 24 distances to whatever is around it, and where the goal is. It answers with eight: throttle, steering, five rockets, and turning in the air. It has three layers of 256 units.
- **It learns by trying.** 200 cars practise at once, faster than real time. Whatever turned out better than expected becomes more likely (PPO).
- **It is paid for arriving.** Small rewards show the way there. Together they are never worth more than arriving, or the car would collect them and leave the goal alone.
- **It learns a trick backwards.** No reward can teach what never happens, and in 400 tries no untrained car got over the wall by luck. So seven in ten attempts begin somewhere further on: above the wall, in the middle of a roll, hanging from the ceiling. The car first learns to land, and last to take off.
- **One level leads to the next.** Every brain but the first begins as the brain of an earlier level. For the course, the ten brains of the small levels taught a single new one.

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
  Zigzag & Loop & CarPark & Ceiling & Traffic -.-> Taught[One brain taught<br>by all ten]
  Taught --> Course[Full course]
```

The long version: [how it works](docs/how-it-works.md).

## Results in detail

The small print in every graph says which runs it shows, how many drives, and what was smoothed. Brackets hold 95% intervals.

### How it was measured

| | |
|---|---|
| **Learner** | PPO (Unity ML-Agents 4.1), driver and critic with 3 layers of 256 units each |
| **Settings** | batches of 2,048 out of 40,960 decisions, 3 epochs, clipping 0.2, learning rate 3e-4 falling to 0 (full course 1e-4), γ 0.995 (full course 0.998) |
| **Input and output** | 89 numbers in, 8 continuous commands out, 16.7 times a second, the same on every level |
| **Simulation** | rigid-body physics at 50 steps a second, 200 cars in 4 processes, about 10,800 decisions a second |
| **Test** | 500 starts from a range of seeds that training cannot use, hardest difficulty, no randomness |
| **Pass mark** | 80%, on Drive 90%, fixed before the training |
| **Uncertainty** | 95% Wilson intervals. One random seed for each level, three for Drive |
| **Computer** | one Mac mini M4, on the processor alone, 12.7 hours of training for all levels and the course |

### Learning curves

![Held-out success on every level during training](results/comparisons/learning_curves.png)

**Figure 1.** Success on starts the brain had never seen, while it trains. Every dot is one saved brain and 100 test drives.

On the harder levels nothing seems to happen for a long time, and then the level falls into place within a few million steps. That comes from learning backwards: only once the car can do the first piece as well does a whole drive succeed. Three tricks took longest: the wall jump 8.0M steps, the barrel roll 16.0M and the ceiling 23.2M. Hole, slot, car park and traffic begin with a brain that has learnt one of the first two, and passed after 2.4 to 4.0M.

Whether an earlier brain really saves time was tested once, on the wall jump. It hardly did: with the brain from Drive and with none at all, the first brain to pass was the one of 8.0M steps ([graph](results/comparisons/transfer_benefit.png)).

### One brain instead of ten

![The one brain that can do everything beside the ten that were trained on one level each](results/comparisons/one_brain_for_all.png)

**Figure 2.** The final brain of the full course on the ten small levels, beside the brains that were trained for them.

One network does almost everything that ten of the same size can. Only on the zigzag is it clearly worse, with 460 of 500 drives (89.3 to 94.1%) instead of 486 (95.4 to 98.3%), p = 0.0004. The barrel roll is a borderline case (p = 0.015, where ten comparisons call for 0.005), and the other differences may well be chance.

### The full course

![Fifty test drives over the full course, from above and from the side](results/runs/Course_s1/trajectories.png)

**Figure 3.** The first fifty test drives over the full course, from above and from the side. 49 reached the goal, and one hit a pillar.

![How each obstacle of the course was learnt](results/runs/Course_s1/obstacles_in_training.png)

**Figure 4.** How many cars get past each obstacle during training: from the start line (blue), and when they start right in front of it (orange).

For 30 million steps hardly a car got over the wall from the start line. They stopped in front of it and waited, because behind it there was only the next obstacle to crash into. All that time they were getting better at each obstacle by itself. Once they had learnt to park at the end, cars came through the whole chain within about a million steps.

### Where it still fails

<img src="results/runs/Course_s1/between_the_pillars.png" width="600" alt="1,500 drives through the zigzag seen from above, 17 of which hit a pillar">

**Figure 5.** 1,500 drives through the zigzag at the start of the course, seen from above.

To find the rare failures, the final brain drove from 5,000 more starts it had never seen, and 4,931 parked (98.3 to 98.9%). All 69 failures hit a pillar in the zigzag, 62 of them in the first row. They begin in the narrow strips between the cars that pass a pillar on the left and those that pass it on the right. Whoever got through the zigzag also got to the end.

### What these results do not show

- **How much is luck.** Only Drive was trained more than once: with three random seeds, and all three passed. Every other level and the course were trained once with their final settings.
- **That it can handle new obstacles.** The course has one layout, and the free bay is always the same one.
- **That it can do the easier versions as well.** In the end training only shows the hardest one. The final brain parks from 343 of 500 starts (64.4 to 72.5%) on the easiest zigzag and from 396 of 500 (75.4 to 82.5%) in the easiest car park.

[What else is still open](docs/report.md#what-is-still-open)

## What went wrong

The attempts that failed taught more than those that passed. All of them are in this repository, with their graphs.

### A reward that can be cheated

![Reward and success with two rewards, at two weights](results/comparisons/ablation_reward.png)

**Figure 6.** Two versions of the reward for coming closer, at a low weight (top) and at a high one (bottom). One charges for driving away (blue), the other does not (orange).

At the low weight both pass: 453 of 500 test drives (87.7 to 92.9%) with the charge, 500 of 500 (99.2 to 100.0%) without it. At the high weight the cars that pay nothing for driving away shuttle over the goal for ever, and 0 of 500 parked (0.0 to 0.8%), against 499 of 500 (98.9 to 100.0%) with the charge. In training the shuttling earned up to 10.2 per drive, where parking pays 3 at most. [Drive](docs/levels/drive.md#a-reward-that-can-be-cheated)

### What the car cannot see it cannot learn

![What the critic expects of cars, against what they went on to earn](results/comparisons/ablation_roll_seen.png)

**Figure 7.** What the critic, the network that judges situations, expects of cars behind the wall, against what they went on to earn. On the dashed line it is right.

Four trainings on the barrel roll failed. The critic showed why: it expected 0.41 of cars that had not rolled and could no longer succeed (they earned -0.17), and 0.72 of those that had (1.24). None of the 89 numbers said whether the car had already rolled, because a full turn ends as it began. With that made visible the critic was right, and the fifth training passed with 500 of 500 (99.2 to 100.0%). [Barrel roll](docs/levels/roll.md#why-four-attempts-failed)

### Every new level wiped out the ones before

![How well each brain does on every level](results/comparisons/retention_matrix.png)

**Figure 8.** Every row is one brain, tested on all levels, with 100 drives for each cell.

The brain that had learnt the ceiling could no longer do the barrel roll it came from: 0 of 100 (0.0 to 3.7%), down from 100 of 100 (96.3 to 100.0%). So the ten brains taught a single new one, which took 25 minutes ("All levels, taught"). It then trained on the course while 40% of the cars went on practising the small levels ("Course"). [Full course](docs/levels/course.md#one-brain-for-everything)

### Two more lessons

- **A crash was cheaper than waiting**, so the first car learnt to dive at its goal. [Drive](docs/levels/drive.md)
- **A perfect score can mean that the test is too easy.** The first brain for the ceiling only tapped it. [Ceiling](docs/levels/ceiling.md#the-first-check-was-too-easy)

The [report](docs/report.md) tells the whole story.

## Install it

You need a Mac with Apple silicon, 15 GB of free disk space, [Unity 6000.3.31f1](https://unity.com/releases/editor/whats-new/6000.3.31f1) with a licence (the Personal one is free), and [Miniforge](https://conda-forge.org/download). Then:

```bash
git clone <the address of this repository> rocket-car
cd rocket-car
make setup
make build
make play
```

`make setup` fetches ML-Agents and creates the Python environment, `make build` builds the app, and `make play` opens it. Drive with W, A, S, D, lift off with Space, or press **N** to watch a scripted pilot. **H** shows all keys. [Installation](docs/installation.md) explains every step and what to do if one fails.

## Train your own brain

**There are no trained brains in this repository**, only everything that is needed to make them. The first one takes ten minutes:

```bash
make train RUN=Drive_s1
make eval RUN=Drive_s1
make showcase RUN=Drive_s1
make build
make play
```

`make train` lets 200 cars practise. `make eval` tests the brain on starts it has never seen; expect about 100%. `make showcase` and `make build` put it into the app: press **M** for sixty cars with your brain, or **G** for one that follows your mouse.

While it trains, `make watch RUN=Drive_s1` shows sixty cars with the newest brain, and `make tensorboard` the learning curves. Afterwards `make plots RUN=Drive_s1`, `make video RUN=Drive_s1` and `make page RUN=Drive_s1` make graphs, a film and one page about the run, just like [the published ones](results/README.md).

**[Training](docs/training.md) is the full guide**: all twelve steps to the full course, trying your own rewards and settings, and what to do if a car does not learn. `make help` lists every command.

## What is where

| | |
|---|---|
| [`unity/`](unity) | the simulation: car, levels, app, scripted pilots, tests |
| [`python/`](python) | training, testing, graphs and films |
| [`configs/`](configs) | training settings and reward weights, one file of each per level |
| [`scripts/`](scripts), [`Makefile`](Makefile) | installing, building, and a short command for everything |
| [`docs/`](docs/README.md) | guides, the report, and an analysis of every level |
| [`results/`](results/README.md) | every graph and film, with a page for each run |

## Documentation

- **Using it:** [installation](docs/installation.md), [playing](docs/playing.md), [training](docs/training.md)
- **Understanding it:** [how it works](docs/how-it-works.md), [the code](docs/code.md), [the full course](docs/course.md)
- **What came out:** [report](docs/report.md), [analysis of every level](docs/levels/README.md), [log of all experiments](docs/experiments.md), [design decisions](docs/decisions.md), [all graphs and films](results/README.md)

## Acknowledgements

It was made with the help of [Claude](https://claude.com), Anthropic's AI model, which created and managed the environment in Unity and wrote and maintained the documentation.
The learning is done by [Unity ML-Agents](https://github.com/Unity-Technologies/ml-agents). One function of the trainer is theirs with measurements added, under [their licence](python/LICENSE-ML-AGENTS.txt).

## License

[MIT](LICENSE). The function from ML-Agents named above keeps its own licence, Apache 2.0.
