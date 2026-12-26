# Hole

A wall 13 m high reaches from one edge of the platform to the other. Its only opening is a hole, 5 m above the floor. The car has to fly through it, land behind the wall and stop in a ring, all within 25 seconds. The hole shrinks from
9 x 6 m to 3.4 x 2.4 m. A car is 1.86 m wide and 0.96 m high.

![Sixty cars fly through the hole](../media/hole.webp)

**Passed at the first attempt.** The brain parks from 500 of 500 (100.0%, 99.2 to 100.0%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.

![One drive in one picture](../../results/runs/Hole_s1/sequence.png)

**[The film](../../results/runs/Hole_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from the [barrel roll](roll.md) to the final one, and at the end single cars up close.

## It flies through cleanly

**In [the video that inspired this project](https://www.youtube.com/watch?v=jnKVe2eIlGo) the cars rammed the wall and tumbled through the hole.** That was cheap, because touching the wall cost too little. Here every second in which the body touches anything costs -0.5, so half a second against the edge costs more
than the hole pays, and a hard touch ends the drive.

It worked: **of 500 test drives through the smallest hole, 0 touched the wall at all.** Seen from behind, at the moment when the middle of the car is in the wall:

![Where the cars pass the hole](../../results/runs/Hole_s1/through_the_hole.png)

They pass it at 11 m/s and nearly always in the same place: 0.13 m of scatter to the side and 0.05 m in height. The tightest of the recorded flights still left 0.30 m to the edge.

## It was the easiest level in the air

**The brain from the barrel roll could almost do it.** Without ever having seen this level, it flew through the widest hole in 84 of 400 (21.0%, 17.3 to 25.3%) tries. A new brain managed 0 of 400 (0.0%, 0.0 to 1.0%). So all that was left to learn was where to fly
through. Half of the usual starts succeeded after 0.70M steps, nine in ten after 1.10M. Then the hole began to shrink, and after 3.15M it had its smallest size. The [wall jump](wall.md) had taken
5.15M steps to begin at all. This is the first level on which the brain of an earlier one saved most of the work.

![Which part of the way each brain can do](../../results/runs/Hole_s1/learnt_backwards.png)

![Dashboard](../../results/runs/Hole_s1/dashboard.png)

![Fifty flights](../../results/runs/Hole_s1/trajectories.png)

It parks after 6.1 s, 0.07 m from the middle of the ring; the scripted pilot needs 12 s.

## How it was trained

The same network, controls and PPO settings as on the levels before, starting from the brain that passed the barrel roll, because the one for the [ceiling](ceiling.md) was still training. The run lasted 19.2M steps, 45 minutes with a second run beside it. 70% of the training drives start further on: on the way up, in
the hole, behind the wall or close to the ring. Tests never contain them.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second behind the wall |
| centre | up to +0.3 | together with success: all of it in the middle of the ring, nothing at its edge |
| progress | +0.4 for the whole way | half of it on the way to the hole, half on the way to the ring |
| through | +0.2, once | for passing the hole |
| time | -0.5 for all 25 seconds | always |
| scrape | -0.5 a second | while the body touches anything |
| crash, staying on the roof | -0.3 each | |
| falling off | -1 | |

## Where it is still weak

**It has forgotten how to fly over a wall.** On the wall jump this brain parks from 0 of 100 (0.0%, 0.0 to 3.7%) of the hardest starts, and on the barrel roll from 0 of 100 (0.0%, 0.0 to 3.7%). The brain it started from managed 52 of 100 (52.0%, 42.3 to 61.5%) and 100 of 100 (100.0%, 96.3 to 100.0%). It now looks for a hole where there is none. That is why the
[full course](course.md) begins with [one brain that is taught by all the others](course.md#one-brain-for-everything).

![What each brain can do on each level](../../results/comparisons/retention_matrix.png)

**2 of 1,500 test drives failed**, all on the easiest difficulty: they came through the widest hole and then hit the floor too hard. Since the hole was at its smallest, training showed the car no wider one.

**One seed.** That others pass as well has not been tested.

## Train it yourself

It starts from the brain of the barrel roll, so [train that first](../training.md).

```bash
make train RUN=Hole_s1 CONFIG=configs/Hole.yaml PARENT=Roll_s1
make eval RUN=Hole_s1
make eval RUN=Hole_s1 ARGS='--only practice'
make plots RUN=Hole_s1
make video RUN=Hole_s1
```

After `make showcase RUN=Hole_s1` and `make build` the app has your brain: press **6** for the hole, then **M** for sixty cars.

[All graphs of this run](../../results/runs/Hole_s1/), and [its entry in the log of experiments](../experiments.md#hole_s1).
