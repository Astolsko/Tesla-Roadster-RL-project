# Barrel roll

The same wall, ring and 20 seconds as on the [wall jump](wall.md), and one thing more: in the air the car has to turn over sideways, once all the way round. Without the roll, parking in the ring counts for nothing.
The hardest wall is 4 m high.

![The car jumps the wall and rolls over in the air](../media/roll.webp)

**Passed, at the fifth attempt.** The brain `Roll_s1` rolls, lands and parks from 500 of 500 (100.0%, 99.2 to 100.0%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the
95% Wilson interval. The four brains before it did not manage a single roll from those starts. The definition of success was never loosened.

![One drive in one picture](../../results/runs/Roll_s1/sequence.png)

**[The film](../../results/runs/Roll_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from the wall jump to the final one, and at the end single cars up close.

## Why four attempts failed

Half of the training drives start above the wall, somewhere in the middle of a roll, so that the roll can be learnt backwards, as the jump was. The end of it was soon learnt. But the less of the roll was
already done, the fewer cars tried to finish it. They turned back upright and flew on as they had learnt on the wall jump, which is safe and counts for nothing.

**The first explanation was wrong.** Most first tries end in a crash, so the next two runs made a crash three times cheaper, 0.2 instead of 0.6. It did not help: with 45 to 60 degrees of the roll done,
8% of the cars tried to finish it after 8.0M steps, against 10% before.

**The critic knew the answer.** PPO trains two networks: the driver, and a critic that estimates how much each situation is still worth. The driver learns to steer towards what the critic thinks more of. So the
critic was asked about cars behind the wall that were upright and about to land:

| The car | The critic expected | It went on to earn |
|---|---|---|
| has not rolled and can no longer succeed | +0.41 | -0.17 |
| has rolled | +0.72 | +1.24 |

It could hardly tell the two apart. **A full turn ends exactly as it began, and none of the 89 numbers that the brain sees said whether the car had rolled.** So flying on without a roll looked far better than it was, and
risking one hardly seemed worth it. That was a mistake in the design of the level, not in the learning method: whatever decides about success has to be visible.

**The repair.** Three of the 89 numbers say where the car's roof has to point at the goal. On this level they now stay at zero until half of the roll is done. The critic that sees this is right:

![What two critics say about the same cars](../../results/comparisons/ablation_roll_seen.png)

| Run | What was different | Parked on hard |
|---|---|---|
| [`Roll_s1_first`](../../results/runs/Roll_s1_first/) | the first attempt | 0 of 500 (0.0%, 0.0 to 0.8%) |
| [`Roll_s1_patience`](../../results/runs/Roll_s1_patience/) | drives that get nowhere for 3 s are cut off in training | 0 of 500 (0.0%, 0.0 to 0.8%) |
| [`Roll_s1_crash`](../../results/runs/Roll_s1_crash/) | a crash costs 0.2 instead of 0.6 | 0 of 500 (0.0%, 0.0 to 0.8%) |
| [`Roll_s1_crash_late`](../../results/runs/Roll_s1_crash_late/) | the same, but starting from the last brain of the first attempt | 0 of 500 (0.0%, 0.0 to 0.8%) |
| [`Roll_s1`](../../results/runs/Roll_s1/) | as `Roll_s1_crash`, and **the car can see whether its roll still lies ahead** | 500 of 500 (100.0%, 99.2 to 100.0%) |
| [`Roll_s1_dear`](../../results/runs/Roll_s1_dear/) | as `Roll_s1`, but a crash costs 0.6 again | 481 of 500 (96.2%, 94.1 to 97.6%) |

## How it learnt the roll

![Where the cars try the roll, and where they manage it](../../results/comparisons/ablation_failure.png)

Now the cars went on trying, and the part of the roll that they could manage grew towards its beginning. From the outside that looked like failure: up to 13.90M steps hardly one
usual start succeeded, because nearly all cars went for the roll and crashed. Then its beginning was learnt too, and less than half a million steps later, after 14.35M, nine drives in ten succeeded
over the lowest wall. After 16.20M steps the wall had grown to its full height.

![Dashboard](../../results/runs/Roll_s1/dashboard.png)

## How it flies

It takes off at about 11 m/s, some 17 m before the wall, and climbs with the four corner rockets at 91% of their power. It begins to
turn over while it is still rising, 5.1 m above the ground, and is upside down right above the wall, at 6.7 m. The whole roll takes
1.0 s and ends 5.7 m above the ground, which leaves room to level out and to brake the fall with 83%. The flight lasts
2.9 s, hardly longer than without a roll (2.8 s). All of these are medians of the recorded drives on the hardest wall.
The car stops 0.07 m from the middle of the ring.

![Fifty flights](../../results/runs/Roll_s1/trajectories.png)

## How it was trained

The same network, controls and PPO settings as before, starting from the brain that passed the wall jump. The run lasted 28.8M steps, 73 minutes, with a second run beside it for half of that time. The wall
starts at 1 m and grows to 4 m as the success rate rises. The rewards are those of the [wall jump](wall.md), except for these:

| Reward | Weight | When |
|---|---|---|
| roll | up to +0.4, once | for the share of a full turn, but only when the car lands on its wheels |
| progress | +0.4 for the whole way | on the wall jump it was +0.5: together with height and roll it must not be worth more than success |
| height | up to +0.2, once | on the wall jump it was +0.3 |
| crash, staying on the roof | -0.2 each | on the wall jump it was -0.6 |

**Does it need such a cheap crash?** No. The brain of `Roll_s1_dear` saw its roll just as well, but a crash cost it -0.6. It passed too, with 481 of 500 (96.2%, 94.1 to 97.6%). But it hardly dared to
try: nine usual starts in ten succeeded only after 27.35M steps, instead of 14.35M. So seeing the roll is what made the level possible, and the price of a crash
decides how soon the cars try. That is one run of each, so the exact factor means little.

## Where it is still weak

**It has forgotten part of what it knew.** On Drive this brain parks from 86 of 100 (86.0%, 77.9 to 91.5%) of the hardest starts and on the wall jump from 52 of 100 (52.0%, 42.3 to 61.5%). The brain it started from managed 99 of 100 (99.0%, 94.6 to 99.8%) and 97 of 100 (97.0%, 91.5 to 99.0%).
Over the wall without a roll it mostly crashes: none is asked for there, so from the start it sees what it otherwise sees only after half a roll. That is why the [full course](course.md) begins with [one brain that is taught by all the others](course.md#one-brain-for-everything).

![What each brain can do on each level](../../results/comparisons/retention_matrix.png)

**Two of 1,500 test drives failed**, both over the lowest wall and both by crashing: one did not roll at all, the other came down too hard after its roll.

**One seed.** All six runs on this level started from the same one. That others pass as well has not been tested.

## Train it yourself

It starts from the brain of the wall jump, so [train that first](../training.md). The cheap crash is not in `configs/rewards/Roll.json`, because the level can be learnt without it. But with it the cars dare to try after about half as many steps:

```bash
make train RUN=Roll_s1 CONFIG=configs/Roll.yaml PARENT=Wall_s1 ARGS='--reward crash=-0.2 flipped=-0.2'
make eval RUN=Roll_s1
make eval RUN=Roll_s1 ARGS='--only practice'
make eval RUN=Roll_s1 ARGS='--only tries'
make plots RUN=Roll_s1
make video RUN=Roll_s1
```

After `make showcase RUN=Roll_s1` and `make build` the app has your brain: press **=** for this level, then **M** for sixty cars.

The whole story, attempt by attempt, is in [the log of experiments](../experiments.md#roll-jump-the-wall-with-one-full-roll).
