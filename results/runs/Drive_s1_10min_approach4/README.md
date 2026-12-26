# Drive_s1_10min_approach4

| | |
|---|---|
| Level | [Drive](../../../docs/levels/drive.md) |
| Purpose | reward ablation at four times the weight: approach only, which can be cheated |
| Began with | a new brain |
| Length | 6,400,030 steps in 15.9 minutes |
| Cars | 200 in 4 processes |
| Seed | 1 |
| Reward | success 1, time -0.5, fall -1, crash -0.6, flipped -0.5, approach 2 |
| Parked on easy | 0 of 500 (0.0%, 95% interval 0.0 to 0.8%) |
| Parked on medium | 0 of 500 (0.0%, 95% interval 0.0 to 0.8%) |
| Parked on hard | 0 of 500 (0.0%, 95% interval 0.0 to 0.8%) |

**[The film](learning.mp4)** shows sixty cars from the same starts, with brains from untrained to final.

## At a glance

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

Does it matter where the car starts? Success for every part of the start area.

![Does it matter where the car starts? Success for every part of the start area](spawn_heatmap.png)

## How it drives

Fifty test drives, from above and from the side.

![Fifty test drives, from above and from the side](trajectories.png)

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
