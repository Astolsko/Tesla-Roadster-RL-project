# Zigzag

Four rows of pillars 6 m high stand from edge to edge of the platform, every other row shifted by half a gap, and behind them lies the ring to stop in. The gaps shrink from 6 m on the easiest difficulty to 3.4 m on the hardest; the car is
1.86 m wide. A row counts only below the tops of its pillars, so flying over them does not help. The car has 30 seconds.

![The car drives through four rows of pillars](../media/zigzag.webp)

**Passed at the first attempt.** The brain parks from 486 of 500 (97.2%, 95.4 to 98.3%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.

![One drive in one picture](../../results/runs/Zigzag_s1/sequence.png)

**[The film](../../results/runs/Zigzag_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from [Drive](drive.md) to the final one, and at the end single cars up close.

## It does not weave at all

The scripted pilot swings left and right. The car found something better: because every other row is shifted by half a gap, **one straight line at a slant leads through all four rows.** The fifty recorded drives pass the rows 0.17 m from such a line (median; the
worst 1.2 m), at an angle of 12 degrees and at 13 m/s. The car lines up on the way to the first row, drives straight on, and turns towards the ring only behind the last one.

![Fifty drives](../../results/runs/Zigzag_s1/trajectories.png)

It parks after 7.5 s, 0.10 m from the middle of the ring; the scripted pilot needs 11.3 s. It never leaves the ground. 12 of the 14 failures hit the first row, after a start that pointed far away from every gap.

## Learnt by heart

The same brain is worse where the pillars stand further apart: 448 of 500 (89.6%, 86.6 to 92.0%) on the medium difficulty and only 323 of 500 (64.6%, 60.3 to 68.7%) on the easiest one. After 3.2M steps it had still managed 90 of 100 there.

![Success as training goes on](../../results/runs/Zigzag_s1/eval_success_vs_steps.png)

Wider gaps need another angle, and from 7.70M steps on it only ever met the narrowest ones. So it does not simply steer by what its rays show: it knows by heart where the pillars stand on the hardest difficulty. For passing the level that does not matter. On the
[full course](course.md) the gaps are 3.8 m wide, somewhere in between, so the brain for the course was taught on all difficulties and practised on the course itself.

![Dashboard](../../results/runs/Zigzag_s1/dashboard.png)

## How it was trained

The same network, controls and PPO settings as on the other levels, starting from the brain that passed Drive. The run lasted 19.2M steps, 37 minutes. 70% of the training drives start further on: between the rows, behind them or close to the ring. Tests never contain them.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second in the ring |
| centre | up to +0.3 | together with success: all of it in the middle of the ring |
| progress | +0.4 for the whole way | an equal share for each of the four rows and the ring |
| through | +0.2 for all rows | for getting past a row |
| time | -0.5 for all 30 seconds | always |
| scrape | -0.5 a second | while the body touches anything |
| crash, staying on the roof | -0.35 each | |
| falling off | -1 | |

**One seed.** That others pass as well has not been tested.

## Train it yourself

It starts from the brain of Drive, so [train that first](../training.md).

```bash
make train RUN=Zigzag_s1 CONFIG=configs/Zigzag.yaml PARENT=Drive_s1
make eval RUN=Zigzag_s1
make eval RUN=Zigzag_s1 ARGS='--only practice'
make plots RUN=Zigzag_s1
make video RUN=Zigzag_s1
```

After `make showcase RUN=Zigzag_s1` and `make build` the app has your brain: press **2** for the zigzag, then **M** for sixty cars.

[All graphs of this run](../../results/runs/Zigzag_s1/), and [its entry in the log of experiments](../experiments.md#zigzag_s1).
