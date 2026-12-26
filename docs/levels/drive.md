# Drive

The first level: get to a ring on the ground and stop in it. The car starts somewhere on a flat platform of 50 by 50 m, facing any way. Within 20 seconds it has to stop inside a ring of 2 m radius and stand there for one second,
slow, upright and on at least three wheels. This definition was never loosened.

![Sixty trained cars drive to the ring and stop in it](../media/drive.webp)

**Passed.** Three brains learnt this from nothing, each with its own random seed, in 6.4M steps. On a Mac mini M4 with nothing else to do that takes 10 minutes. Together they failed in
8 of 4,500 test drives.

| Run | Seed | Easy | Medium | Hard | Every checkpoint good since | Training |
|---|---|---|---|---|---|---|
| `Drive_s1` | 1 | 499 of 500 (99.8%, 98.9 to 100.0%) | 499 of 500 (99.8%, 98.9 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) | 2.4M steps | 6.4M steps, 10 min |
| `Drive_s2` | 2 | 499 of 500 (99.8%, 98.9 to 100.0%) | 499 of 500 (99.8%, 98.9 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) | 2.4M steps | 6.4M steps, 15 min |
| `Drive_s3` | 3 | 498 of 500 (99.6%, 98.6 to 99.9%) | 500 of 500 (100.0%, 99.2 to 100.0%) | 498 of 500 (99.6%, 98.6 to 99.9%) | 3.2M steps | 6.4M steps, 15 min |

Every brain was tested on 500 starts for each difficulty, none of them ever used in training, and acted without randomness. In brackets: the 95% Wilson interval. To open the next level, a brain needs 90% on hard.

![Held-out success of the three seeds during training](../../results/comparisons/seed_comparison.png)

**[The film](../../results/runs/Drive_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from untrained to final.

![Sixty cars with four brains](../../results/runs/Drive_s1/crowd.png)

## How it learnt

A network with three layers of 256 units sees 89 numbers and answers with 8 commands, about 17 times a second. PPO trains it on 200 cars in 4 processes, at about 10,800 steps a second. The difficulty starts easy and follows the
success rate: the goal moves further away and closer to the edge. ([How all of this works](../how-it-works.md))

![Dashboard of the first seed](../../results/runs/Drive_s1/dashboard.png)

All three brains went through the same stages:

1. **Stay on the platform.** At first most cars drive off the edge (green). That is soon over.
2. **Wait.** They stand about until the time is up (yellow), and now and then one of them parks.
3. **Park.** From about 1.5M steps on parking becomes the rule. Then the difficulty rises, and 5.3 minutes after the start it is at its hardest.

After that the updates get smaller and smaller (KL divergence), and held-out success stays where it is. That plateau is why the training ends here.

## What it is paid

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second |
| centre | up to +0.3 | together with success: all of it in the middle of the ring, nothing at its edge |
| progress | +0.5 for the whole way | every metre closer earns, every metre further away costs the same |
| time | -0.5 for all 20 seconds | always |
| crash | -0.6 | the body hits something at 3 m/s or more |
| fall | -1 | off the platform |
| flipped | -0.5 | two seconds on its roof |

## What failed first, and what changed

It took five attempts to get here. Each run below lasted 6.4M steps, about ten minutes, and changed one thing.

| Run | The one change | Parked on hard | What the car did |
|---|---|---|---|
| [`Drive_s1_10min`](../../results/runs/Drive_s1_10min/) | none: the first settings | 0 of 500 (0.0%, 0.0 to 0.8%) | It leapt at the goal and crashed there. That was cheaper than waiting next to it. |
| [`Drive_s1_10min_time`](../../results/runs/Drive_s1_10min_time/) | time costs 0.1 instead of 0.5 | 0 of 500 (0.0%, 0.0 to 0.8%) | Many cars still dived. |
| [`Drive_s1_10min_crash`](../../results/runs/Drive_s1_10min_crash/) | a crash costs 0.6 instead of 0.2 | 0 of 500 (0.0%, 0.0 to 0.8%) | It stopped right at the goal, but balanced on its rear wheels until the time was up. |
| [`Drive_s1_10min_landing`](../../results/runs/Drive_s1_10min_landing/) | a little reward for every wheel on the ground | 0 of 500 (0.0%, 0.0 to 0.8%) | The same, rocking. |
| [`Drive_s1_10min_rocketsoff`](../../results/runs/Drive_s1_10min_rocketsoff/) | a rocket fires only on a positive command | 453 of 500 (90.6%, 87.7 to 92.9%) | It drives and parks. 47 cars stopped just short of the ring. |
| [`Drive_s1_10min_centre`](../../results/runs/Drive_s1_10min_centre/) | up to 0.3 more for the middle of the ring | 500 of 500 (100.0%, 99.2 to 100.0%) | It parks further in. The three seeds above repeat this run. |

**The controls were the first cause.** A new brain answers about 0 to everything, and that used to mean half power on every rocket. An untrained car parked by luck in 0 of 400 (0.0%, 0.0 to 1.0%) tries from
right beside the goal, and no reward can teach what never happens. Since 0 means "off", it is 93 of 400 (23.2%, 19.4 to 27.6%).

![The two meanings of 0](../../results/comparisons/ablation_controls.png)

**The reward was the second.** Any place inside the ring paid the same, so the brain aimed for its near edge, and small errors ended outside. In training the random noise nudged such cars in, which hid the
mistake: with that noise the same brain parks 500 of 500 (100.0%, 99.2 to 100.0%), without it 453 of 500 (90.6%, 87.7 to 92.9%). Now that the middle pays more, half of the cars on
these starts stop within 0.45 m of it instead of 1.21 m, and the farthest at 1.15 m, well inside.

![What paying for the middle does](../../results/comparisons/ablation_centre.png)

How much of the gain in success comes from this reward cannot be said from one run each: the run `Drive_s1_10min_approach` below did without it, and also parked 500 of 500 (100.0%, 99.2 to 100.0%). But its
farthest car stopped at 1.99 m, right at the edge of the ring. The new reward buys a margin.

## A reward that can be cheated

In [the video that inspired this project](https://www.youtube.com/watch?v=jnKVe2eIlGo) the first cars were paid for every metre closer to the goal but charged nothing for driving away, and they shuttled back and forth forever. Two pairs of
runs tried that on purpose.

**At the usual weight it did not happen.** [`Drive_s1_10min_approach`](../../results/runs/Drive_s1_10min_approach/) parked 500 of 500 (100.0%, 99.2 to 100.0%). Success pays twice as much there as the whole way to the goal, so driving
back and forth is hardly worth more than parking.

**At four times the weight it did.** Until about 0.8M steps the car learnt to park, just like its twin. Then it found something that pays more: shuttling back and forth over the goal, about four times in each
attempt, without ever stopping. Its reward climbed to 10.2, although parking can earn 3 at most, and it parked 0 of 500 (0.0%, 0.0 to 0.8%). Its twin
[`Drive_s1_10min_signed4`](../../results/runs/Drive_s1_10min_signed4/) earns the same for every metre but pays for driving away, and parked 499 of 500 (99.8%, 98.9 to 100.0%).

Much reward and no success is what the alert "reward without success" looks for. It went off in this run and in no other since the car can park. This is what it looks like, and [the film](../../results/runs/Drive_s1_10min_approach4/learning.mp4) (a download) shows how it came about:

![Sixty cars shuttle over the goal and never stop](../media/cheat.webp)

![Signed progress against approach only](../../results/comparisons/ablation_reward.png)

## Where it is still weak

**At the edge.** To find the rare failures, each brain drove 5,000 more of the hardest starts. Together they parked 14,954 of 15,000 (99.69%, 99.59 to 99.77%). The car turns with a radius of about 4 m, so close to
an edge it has to back up first, and sometimes it does not. The cars that stopped short had a goal very close by.

| The car starts | Drives | Failed | Drove off | Hung on the edge | Stopped short |
|---|---|---|---|---|---|
| 4 to 5 m from an edge | 1,332 | 18 (1.4%) | 15 | 3 | 0 |
| 5 to 6 m from an edge | 1,266 | 6 (0.5%) | 5 | 1 | 0 |
| 6 to 8 m from an edge | 2,562 | 10 (0.4%) | 7 | 2 | 1 |
| further than 8 m from every edge | 9,840 | 12 (0.1%) | 1 | 1 | 10 |

**It never takes off.** This level does not ask for it. The [wall](wall.md) has to teach flying from the beginning.

## Train it yourself

Ten minutes, and every other level builds on it:

```bash
make train RUN=Drive_s1
make eval RUN=Drive_s1
make plots RUN=Drive_s1
make video RUN=Drive_s1
make showcase RUN=Drive_s1
make build
make play
```

In the app press **1** for this level, then **M** for sixty cars with your brain. [Training](../training.md) explains every step.

All graphs: [`Drive_s1`](../../results/runs/Drive_s1/), [`Drive_s2`](../../results/runs/Drive_s2/), [`Drive_s3`](../../results/runs/Drive_s3/). Every run with its hypothesis, written down beforehand: [experiments](../experiments.md).
