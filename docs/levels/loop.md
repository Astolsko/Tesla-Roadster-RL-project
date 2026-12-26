# Ramp and loop

The car takes a ramp 7 m long, which rises at 5 degrees on the easiest difficulty and at 12 on the hardest, drives all the way round a loop 15 m high that winds sideways like a corkscrew, and stops in a ring. It has 30 seconds.

![The car drives round the loop](../media/loop.webp)

**Passed at the first attempt.** The brain parks from 500 of 500 (100.0%, 99.2 to 100.0%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.

![One drive in one picture](../../results/runs/Loop_s1/sequence.png)

**[The film](../../results/runs/Loop_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from [Drive](drive.md) to the final one, and at the end single cars up close.

## It keeps its wheels on the track

The rule asks for three wheels on the track at every eighth of the way round, so a car could cheat by flying from one check to the next. It does not. **In all fifty recorded drives all 4 wheels are on the track for 100% of the
way** between the first and the last eighth. It goes over the top at 22 m/s with its main rocket on, and needs 1.6 s for all of that. In 0 of 500 hard drives the body touched anything.

![Fifty drives](../../results/runs/Loop_s1/trajectories.png)

It parks after 8.1 s, 0.05 m from the middle of the ring; the scripted pilot needs 14 s.

**At first nobody could drive round this loop**, not even the scripted pilot. The physics engine looks for contacts ahead of a fast car, and on the curved track it found some where there were none. Now the wheels drive on the surface, and the body can only hit a core 25 cm behind it.

## Learnt backwards, quarter by quarter

Drive's brain could already drive and stop, so the way behind the loop worked from the beginning. Then each quarter of the loop was learnt, the last one first:

![From where each brain finds the way](../../results/runs/Loop_s1/learnt_backwards.png)

All that time no car arrived from the usual start. At first they all waited at the ramp, later most of them took it and got no further than the loop: 0 of 100 parked after 5.6M steps, even on the easiest difficulty. After 6.4M steps 100 of 100 did. The ramp was at its steepest after 9.45M steps, and every brain from
8.0M steps on passes the level.

![Dashboard](../../results/runs/Loop_s1/dashboard.png)

## How it was trained

The same network, controls and PPO settings as on the other levels, starting from the brain that passed Drive. The run lasted 19.2M steps, 47 minutes, half of the time with a second run beside it. 70% of the training drives start further on: in front of the loop, on it, behind it, or
close to the ring. Tests never contain them.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second in the ring |
| centre | up to +0.3 | together with success: all of it in the middle of the ring |
| progress | +0.4 for the whole way | an equal share for each of the nine goals |
| contact | +0.2 for all of them | for three wheels on the ramp and at every eighth of the loop |
| align | +0.1 for all of them | for having the roof where it belongs there |
| time | -0.5 for all 30 seconds | always |
| scrape | -0.5 a second | while the body touches anything |
| crash, staying on the roof | -0.3 each | |
| falling off | -1 | |

**One seed.** That others pass as well has not been tested.

## Train it yourself

It starts from the brain of Drive, so [train that first](../training.md).

```bash
make train RUN=Loop_s1 CONFIG=configs/Loop.yaml PARENT=Drive_s1
make eval RUN=Loop_s1
make eval RUN=Loop_s1 ARGS='--only practice'
make plots RUN=Loop_s1
make video RUN=Loop_s1
```

After `make showcase RUN=Loop_s1` and `make build` the app has your brain: press **4** for the loop, then **M** for sixty cars.

[All graphs of this run](../../results/runs/Loop_s1/), and [its entry in the log of experiments](../experiments.md#loop_s1).
