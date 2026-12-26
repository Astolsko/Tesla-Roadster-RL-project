# Course_s1

| | |
|---|---|
| Level | [Full course](../../../docs/levels/course.md) |
| Practised beside it | Drive, Zigzag, Wall jump, Barrel roll, Ramp and loop, Ceiling, Hole, Slot, Car park, Traffic |
| Purpose | the full course, from the brain that was taught by those of all small levels |
| Began with | the brain of [`Taught_s1`](../Taught_s1) |
| Length | 90,000,317 steps in 152.7 minutes |
| Cars | 200 in 4 processes |
| Seed | 1 |
| Parked on Full course | 493 of 500 (98.6%, 95% interval 97.1 to 99.3%) |
| Parked on Drive, hard | 498 of 500 (99.6%, 95% interval 98.6 to 99.9%) |
| Parked on Zigzag, hard | 460 of 500 (92.0%, 95% interval 89.3 to 94.1%) |
| Parked on Wall jump, hard | 495 of 500 (99.0%, 95% interval 97.7 to 99.6%) |
| Parked on Barrel roll, hard | 493 of 500 (98.6%, 95% interval 97.1 to 99.3%) |
| Parked on Ramp and loop, hard | 500 of 500 (100.0%, 95% interval 99.2 to 100.0%) |
| Parked on Ceiling, hard | 500 of 500 (100.0%, 95% interval 99.2 to 100.0%) |
| Parked on Hole, hard | 500 of 500 (100.0%, 95% interval 99.2 to 100.0%) |
| Parked on Slot, hard | 500 of 500 (100.0%, 95% interval 99.2 to 100.0%) |
| Parked on Car park, hard | 468 of 500 (93.6%, 95% interval 91.1 to 95.4%) |
| Parked on Traffic, hard | 500 of 500 (100.0%, 95% interval 99.2 to 100.0%) |

**[The film](learning.mp4)** shows sixty cars from the same starts, with brains from untrained to final.

## At a glance

One drive in one picture: the final brain's car at several moments, from a start that training never used.

![One drive in one picture: the final brain's car at several moments, from a start that training never used](sequence.png)

Sixty cars from the same starts, with brains that have trained for longer and longer.

![Sixty cars from the same starts, with brains that have trained for longer and longer](crowd.png)

The whole training on one sheet: reward, success, difficulty, how episodes end, the health of the updates, and speed.

![The whole training on one sheet: reward, success, difficulty, how episodes end, the health of the updates, and speed](dashboard.png)

## How well it does

Every saved brain, tested without randomness on starts that training never used. Band: 95% interval.

![Every saved brain, tested without randomness on starts that training never used](eval_success_vs_steps.png)

The same, against minutes of training.

![The same, against minutes of training](eval_success_wallclock.png)

The final brain on many more of those starts. The dashed line is what it needs to pass.

![The final brain on many more of those starts](success_by_difficulty.png)

How many drives get past each obstacle of the course, for every saved brain.

![How many drives get past each obstacle of the course, for every saved brain](how_far.png)

At which obstacle the failed drives of the final brain end, and how.

![At which obstacle the failed drives of the final brain end, and how](where_it_ends.png)

Does it matter where the car starts? Success for every part of the start area.

![Does it matter where the car starts? Success for every part of the start area](spawn_heatmap.png)

Where the car comes to rest, seen from above, and how fast it arrived.

![Where the car comes to rest, seen from above, and how fast it arrived](landing_scatter.png)

How long a successful drive takes.

![How long a successful drive takes](time_to_goal.png)

How far from the middle it stops, how upright, and how softly it lands.

![How far from the middle it stops, how upright, and how softly it lands](landing_quality.png)

## How it drives

Fifty test drives, from above and from the side.

![Fifty test drives, from above and from the side](trajectories.png)

The paths of many cars through the pillars, and of those that hit one.

![The paths of many cars through the pillars, and of those that hit one](between_the_pillars.png)

One drive in detail: speed, height, tilt, and every command of the brain.

![One drive in detail: speed, height, tilt, and every command of the brain](behaviour_trace.png)

## How it learnt

Reward per episode. The task gets harder as the car improves, so a flat stretch need not mean standstill.

![Reward per episode](reward_curve.png)

The same, against minutes of training.

![The same, against minutes of training](reward_curve_wallclock.png)

What each term of the reward contributes. All panels share one scale.

![What each term of the reward contributes](reward_components.png)

How the episodes end: parked, crashed, fallen, out of time or upside down.

![How the episodes end: parked, crashed, fallen, out of time or upside down](outcomes_stacked.png)

Success in training, and the difficulty that follows it.

![Success in training, and the difficulty that follows it](curriculum.png)

From where on the way does each saved brain get to the end? Shows which part was learnt first.

![From where on the way does each saved brain get to the end? Shows which part was learnt first](learnt_backwards.png)

How good the brain is at each obstacle of the course, and how many cars get that far.

![How good the brain is at each obstacle of the course, and how many cars get that far](obstacles_in_training.png)

What the critic, the part of the brain that judges situations, expects from each part of the course.

![What the critic, the part of the brain that judges situations, expects from each part of the course](worth_of_the_way.png)

## Was the training healthy?

How far each update moves the brain, how much it still explores, and how well its critic predicts. Shaded: healthy by rule of thumb.

![How far each update moves the brain, how much it still explores, and how well its critic predicts](ppo_health.png)

The losses of driver and critic. They tell little about success.

![The losses of driver and critic](loss_curves.png)

What the critic expected against what really followed. Perfect is the dashed line.

![What the critic expected against what really followed](value_calibration.png)

Learning rate, clipping and exploration bonus, as they fall to the end of the run.

![Learning rate, clipping and exploration bonus, as they fall to the end of the run](schedules.png)

Steps per second, processor and memory.

![Steps per second, processor and memory](throughput.png)

[All results](../../README.md)
