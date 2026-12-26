# Slot

A wall 13 m high reaches from one edge of the platform to the other. Its only opening is an upright slot, and **the slot is narrower than the car**: 1.6 m against 1.86 m. But the car is only 0.96 m high. So it has to fly up, lie down on
its side in the air, slip through, get upright again, land and stop in a ring, all within 25 seconds. The middle of the slot is 7 m above the floor. It shrinks from 1.8 x 7 m to 1.6 x 5 m.

![The car slips through the slot on its side](../media/slot.webp)

**Passed at the first attempt.** The brain parks from 500 of 500 (100.0%, 99.2 to 100.0%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.

![One drive in one picture](../../results/runs/Slot_s1/sequence.png)

**[The film](../../results/runs/Slot_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from the [hole](hole.md) to the final one, and at the end single cars up close.

## It really flies on its side

A perfect score can mean that the check is too easy, as it did at first on the [ceiling](ceiling.md). So before believing this one, it was worth looking at how the cars get through. Seen from behind, at the moment when the middle of the car is in the wall:

![Where the cars pass the slot](../../results/runs/Slot_s1/through_the_hole.png)

- **It lies on its side by 90 degrees** and stays there for only 0.8 s. It is last upright 7 m before the wall and first upright again 8 m behind it.
- **It leaves 0.18 m of room at the closest edge**, and at least 0.11 m in every one of the fifty recorded drives. It passes at 11 m/s.
- **In 4 of 500 drives the body touched anything at all**, for a moment, and all of those parked. Every second in which the body touches something costs
  -0.5, and a hard touch ends the drive.

It has to be that quick because a car on its side has no lift: its rockets push sideways. It throws itself upwards, tips over near the top of its flight and is upright again before it falls.

## Learnt far faster than expected

The expectation written down before the run was that the usual starts begin to succeed after 10 to 25 million steps. **Half of them did after 2.00M steps, nine in ten after 2.55M.** The
slot had its smallest size after 4.35M steps, and every brain from 2.4M steps on passes the level. So the run was much longer than it had to be. Without any training on this level, luck never got a car through from the usual starts: 0 of 400 (0.0%, 0.0 to 1.0%) tries.

The way was learnt from its end back to its start. The brain from the hole could already catch a car behind the wall. Then it learnt to lie down in front of the slot, and last to fly there from the ground:

![Which part of the way each brain can do](../../results/runs/Slot_s1/learnt_backwards.png)

![Dashboard](../../results/runs/Slot_s1/dashboard.png)

![Fifty flights](../../results/runs/Slot_s1/trajectories.png)

It parks after 6.0 s, 0.07 m from the middle of the ring; the scripted pilot needs 17 s.

## How it was trained

The same network, controls and PPO settings as on the levels before, starting from the brain that passed the hole. The run lasted 40.0M steps, 87 minutes with a second run beside it for most of the time. 70% of the training
drives start further on: on the run at the wall, tipping over, in the slot, behind it or close to the ring. Tests never contain them.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second behind the wall |
| centre | up to +0.3 | together with success: all of it in the middle of the ring, nothing at its edge |
| progress | +0.4 for the whole way | half of it on the way to the slot, half on the way to the ring |
| align | +0.1 | for pointing the roof to the side in front of the slot; given back when it turns away again |
| through | +0.2, once | for passing the slot |
| time | -0.5 for all 25 seconds | always |
| scrape | -0.5 a second | while the body touches anything |
| crash, staying on the roof | -0.35 each | |
| falling off | -1 | |

## Where it is still weak

**It has forgotten most of what the brains before it could do.** Of the hardest starts it parks from 50 of 100 (50.0%, 40.4 to 59.6%) on the hole, the level it came from, and from 0 of 100 (0.0%, 0.0 to 3.7%) on the wall jump. Only driving to a ring, as on Drive, has survived: 100 of 100 (100.0%, 96.3 to 100.0%). That is why the
[full course](course.md) begins with [one brain that is taught by all the others](course.md#one-brain-for-everything).

![What each brain can do on each level](../../results/comparisons/retention_matrix.png)

**One seed.** That others pass as well has not been tested.

## Train it yourself

It starts from the brain of the hole, so [train that first](../training.md).

```bash
make train RUN=Slot_s1 CONFIG=configs/Slot.yaml PARENT=Hole_s1
make eval RUN=Slot_s1
make eval RUN=Slot_s1 ARGS='--only practice'
make plots RUN=Slot_s1
make video RUN=Slot_s1
```

After `make showcase RUN=Slot_s1` and `make build` the app has your brain: press **7** for the slot, then **M** for sixty cars.

[All graphs of this run](../../results/runs/Slot_s1/), and [its entry in the log of experiments](../experiments.md#slot_s1).
