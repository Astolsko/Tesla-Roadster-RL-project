# Ceiling

The car stands on the floor under a ceiling 12 m high. It has to take off, roll over, stick to the ceiling with its wheels, reach a marker up there, let go, roll back and stop in a ring on the floor. It has
30 seconds for all of that. No rocket sits on the roof, so nothing can push the car up once it is upside down: it has to bring enough speed from below. Too fast and it crashes into the ceiling, too slow and it falls.

![The car drives along the ceiling, upside down](../media/ceiling.webp)

**Passed at the first attempt.** The brain does all of it from 500 of 500 (100.0%, 99.2 to 100.0%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.

![One drive in one picture](../../results/runs/Ceiling_s1/sequence.png)

**[The film](../../results/runs/Ceiling_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from the [barrel roll](roll.md) to the final one, and at the end single cars up close.

## The first check was too easy

The task says: stick to the ceiling and drive to the marker. At first the check only asked whether the wheels were on the ceiling at the marker. The brain passed it from
500 of 500 (100.0%, 99.2 to 100.0%) of the hardest starts, but it had found the shortest way to do so: **it flew past, tapped the ceiling for 0.24 s and fell
off again**, still at 7 m/s. That is not what the task means.

**So the check became stricter.** The marker now counts only after a full second on the ceiling without a break, on at least three wheels. That is as long as a landing has to last. It looked as if the training would have to be repeated. But the same
brain passed the strict check without any further training. It had learnt to reach the marker and stay there; it had only never been asked to stay longer. All numbers on this page are from the strict check.

## It learnt the way backwards

**Luck never touches the marker.** From the usual starts a new brain does so in 0 of 400 (0.0%, 0.0 to 1.0%) tries, and the brain from the barrel roll in 0 of 400 (0.0%, 0.0 to 1.0%). So 70% of the training drives start further on: climbing, rolling over,
hanging from the ceiling, rolling back, coming down, or close to the ring. They count neither for the difficulty nor in any success rate, and tests never contain them.

![Which part of the way each brain can do](../../results/runs/Ceiling_s1/learnt_backwards.png)

For 20.95M steps, more than half of the training, the usual starts showed nothing at all: every car stood on the floor until its time was up. From the outside that looked like a failure. But the front moved back all the while, from the landing to the
ceiling and from there down to the floor. When it arrived, half of the usual starts succeeded within half a million steps, and nine in ten after 22.60M.

![Dashboard](../../results/runs/Ceiling_s1/dashboard.png)

## How it flies

It hardly drives at all before it takes off, at 1.8 m/s. It shoots up with all corner rockets, rolls over on the way and meets the ceiling 2.0 s later, at 7.7 m/s and 1.5 m from the marker. There it brakes to a
standstill within 3.1 m, hangs on for 1.1 s in all, and lets go. The fall and the roll back take 1.9 s. It parks after 7.4 s, 0.09 m from the middle of the ring. The scripted pilot needs 14 s for the same way.
All of these are medians of the recorded drives on the hardest difficulty.

![Fifty flights](../../results/runs/Ceiling_s1/trajectories.png)

## How it was trained

The same network, controls and PPO settings as on the levels before, starting from the brain that passed the barrel roll. The run lasted 40.0M steps, 108 minutes with a second run beside it. The hardest difficulty puts the marker up to 20 m away from the start, the easiest 8 m.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second, after the marker |
| centre | up to +0.3 | together with success: all of it in the middle of the ring, nothing at its edge |
| progress | +0.4 for the whole way | half of it on the way to the marker, half on the way to the ring |
| align | up to +0.2, once | turning over close to the ceiling |
| contact | up to +0.2, once | wheels on the ceiling |
| time | -0.5 for all 30 seconds | always |
| crash, staying on the roof | -0.25 each | on the wall jump it was -0.6. A car that must not fail does not try |
| falling off | -1 | |

The car has to give align and contact back if it lets go before the marker. So hopping up and down under the ceiling earns nothing.

## Where it is still weak

**It flies most of the way to the marker.** It aims so well that only the last 3 m are driven on the ceiling.

**It has forgotten how to fly over a wall.** On the wall jump this brain parks from 0 of 100 (0.0%, 0.0 to 3.7%) of the hardest starts and on the barrel roll from 0 of 100 (0.0%, 0.0 to 3.7%). The brain it started from managed 52 of 100 (52.0%, 42.3 to 61.5%) and 100 of 100 (100.0%, 96.3 to 100.0%). Driving to a ring, as on Drive, is all that is left:
95 of 100 (95.0%, 88.8 to 97.8%). In 40M steps it never saw a wall. That is why the [full course](course.md) begins with [one brain that is taught by all the others](course.md#one-brain-for-everything).

![What each brain can do on each level](../../results/comparisons/retention_matrix.png)

**One seed.** That others pass as well has not been tested.

## Train it yourself

It starts from the brain of the barrel roll, so [train that first](../training.md).

```bash
make train RUN=Ceiling_s1 CONFIG=configs/Ceiling.yaml PARENT=Roll_s1
make eval RUN=Ceiling_s1
make eval RUN=Ceiling_s1 ARGS='--only practice'
make plots RUN=Ceiling_s1
make video RUN=Ceiling_s1
```

After `make showcase RUN=Ceiling_s1` and `make build` the app has your brain: press **5** for the ceiling, then **M** for sixty cars.

[All graphs of this run](../../results/runs/Ceiling_s1/), and [its entry in the log of experiments](../experiments.md#ceiling_s1).
