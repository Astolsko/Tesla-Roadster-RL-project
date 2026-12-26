# Wall jump

The first flight. A wall reaches from one edge of the platform to the other. Within 20 seconds the car has to get over it, land, and stop in a ring of 2 m radius behind it. The wall is 1 m high on the easiest difficulty and 4 m on the
hardest. Stopping means the same as on [Drive](drive.md), and going round the wall counts as falling off. This definition was never loosened.

![Sixty cars fly over the wall](../media/wall.webp)

**Passed at the first attempt.** The brain `Wall_s1` parks from 497 of 500 (99.4%, 98.3 to 99.8%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.
A second brain, which started from nothing instead of from Drive's, passed as well:

| Run | Seed | Starts from | Half of the drives get over the wall after | The wall is at its highest after | Every checkpoint good since | 500 hard starts at the end |
|---|---|---|---|---|---|---|
| `Wall_s1` | 1 | `Drive_s1` | 5.15M steps | 7.90M steps | 8.0M steps | 497 of 500 (99.4%, 98.3 to 99.8%) |
| `Wall_s1_scratch` | 1 | nothing | 5.40M steps | 8.20M steps | 8.0M steps | 490 of 500 (98.0%, 96.4 to 98.9%) |

![One drive in one picture](../../results/runs/Wall_s1/sequence.png)

**[The film](../../results/runs/Wall_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from Drive to the final one, and at the end single cars up close.

![Sixty cars with four brains](../../results/runs/Wall_s1/crowd.png)

## It learnt the jump backwards

**Luck never leaves the ground.** All four corner rockets have to push hard at once before the car lifts. A new brain got over even the lowest wall, 1 m high, in
0 of 400 (0.0%, 0.0 to 1.0%) tries, and the brain from Drive did no better. No reward can teach what never happens.

**So 70% of the training drives start further on**: climbing in front of the wall, above it, coming down behind it, or close to the goal. They are practice, count neither for the difficulty nor in any
success rate, and tests never contain them. From there luck gets a new brain over the wall in 49 of 131 (37.4%, 29.6 to 45.9%) tries, and into the ring in
21 of 400 (5.2%, 3.5 to 7.9%).

![Which part of the way each brain can do](../../results/runs/Wall_s1/learnt_backwards.png)

The end of the way was learnt first and the take-off last. For 4.75M steps nothing at all showed on the usual starts: every car drove up to the wall and waited there. That is the failure from
[the video that inspired this project](https://www.youtube.com/watch?v=jnKVe2eIlGo). The video's cure, a cost for every moment in front of the wall, was there from the start and was not enough by itself: no car had ever found the way over. Once the climb was learnt,
the rest took a moment, and after 5.35M steps nine drives in ten got over the wall.

![Dashboard](../../results/runs/Wall_s1/dashboard.png)

## How it flies

![Fifty flights](../../results/runs/Wall_s1/trajectories.png)

It takes off at about 10 m/s, some 17 m before the wall, with the four corner rockets at 82% of their power.
Above the wall they are almost off (6%): there the middle of the car is 1.8 m higher than the top of the wall. In the last half second before it lands they brake the fall with
79%. The flight takes 2.8 s, and the whole drive 5.9 s, with the second that the car has to stand still. All of these are medians.

## How it was trained

The same network, controls and PPO settings as on Drive. The wall starts at 1 m and grows to 4 m as the success rate rises. Each run lasted 19.2M steps, 56 minutes with two runs side by side.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second |
| centre | up to +0.3 | together with success: all of it in the middle of the ring, nothing at its edge |
| progress | +0.5 for the whole way | every metre closer earns, every metre further away costs the same |
| height | up to +0.3, once | climbing in front of the wall, up to a metre above its top |
| time | -0.5 for all 20 seconds | always |
| start side | -0.3 for all 20 seconds | in front of the wall, on top of the time |
| crash, staying on the roof | -0.6 each | |
| falling off, going round the wall | -1 each | |

Before the first run it was worked out what this makes cheapest, with later rewards counting less, as the trainer counts them. Every step on the way is worth more than waiting in front of the wall, a failed
attempt is worth more than none, and crashing on purpose is worth least. A test guards that order.

## What the brain from Drive was worth

**Hardly any time.** The brain that already knew how to drive and park got over the wall in half of its drives after 5.15M steps, the one that started from nothing after
5.40M. With one run each that may be chance.

![From Drive's brain and from scratch](../../results/comparisons/transfer_benefit.png)

The hard part of this level is flying, and Drive's brain knows nothing about that. What it did bring, driving up to the wall and stopping in a ring, the other brain learnt from the practice drives long before
either of them took off.

**But it kept what it knew.** The brain that came from Drive still parks on Drive, from 99 of 100 (99.0%, 94.6 to 99.8%) of the hardest starts. The one from scratch has never been trained there and parks from 90 of 100 (90.0%, 82.6 to 94.5%).

![What each brain can do on each level](../../results/comparisons/retention_matrix.png)

## Where it is still weak

**The brain from Drive got worse at low walls.** From the easiest starts, with a wall of 1 m, it parked 100 of 100 times after 6.4M steps, but only 53 of 100 after 9.6M, and
456 of 500 (91.2%, 88.4 to 93.4%) at the end. Those cars fly over the wall and then stop just beside the ring. Since the highest wall was reached, training showed it no lower one, and a flight over a low wall ends elsewhere. The other
brain was trained the same way and parks from 500 of 500 (100.0%, 99.2 to 100.0%), so this can happen but need not.

**On the hardest starts 3 of 500 drives fail.** They all end the same way: the goal lies close behind the wall, the car sinks too early, and its tail hits the top edge of the wall.

**One seed each.** Drive showed with three seeds that its result does not depend on chance. This level has two runs that differ in where they started.

## Train it yourself

It starts from the brain of Drive, so [train that first](../training.md).

```bash
make train RUN=Wall_s1 CONFIG=configs/Wall.yaml PARENT=Drive_s1
make eval RUN=Wall_s1
make eval RUN=Wall_s1 ARGS='--only practice'
make plots RUN=Wall_s1
make video RUN=Wall_s1
```

After `make showcase RUN=Wall_s1` and `make build` the app has your brain: press **3** for the wall, then **M** for sixty cars.

All graphs: [`Wall_s1`](../../results/runs/Wall_s1/), [`Wall_s1_scratch`](../../results/runs/Wall_s1_scratch/). [Their entry in the log of experiments](../experiments.md#wall_s1-wall_s1_scratch).
