# Experiments

The log of every training run, in the order in which they were made. The hypothesis and the pass mark were written down **before** each run, the result and the decision after it. Failed runs stay in, with their graphs.

It is a working diary, kept by Claude, so it is terse, and "I" is Claude. "The plan" is the written brief from which the project started, "the owner" is Abul, whose project it is, and "the video" is [AI Learns to Fly a Car](https://www.youtube.com/watch?v=jnKVe2eIlGo) by Code Bullet, which inspired it.
The [report](report.md) and the [pages about the levels](levels/README.md) tell the same story in order.

Words that come up all the time: **held-out starts** are starts that training never uses. **Usual starts** are those of a whole drive, **practice starts** begin somewhere on the way. **Luck** is what a brain manages by its random exploration, before any training on a level. The **gate** is the success that a level needs to count as passed.
Easy, medium and hard are the difficulties 0, 0.5 and 1.

What every brain can still do on the other levels was tested again, from other starts, whenever a level was added. So the graph `retention_matrix` can differ by a few percent from what an older entry says.

- [Groundwork](#groundwork)
- [Drive: stop inside a ring](#drive-stop-inside-a-ring)
- [Wall: jump the wall](#wall-jump-the-wall)
- [Roll: jump the wall with one full roll](#roll-jump-the-wall-with-one-full-roll)
- [Ceiling: stick to it upside down](#ceiling-stick-to-it-upside-down)
- [Hole: fly through it](#hole-fly-through-it)
- [Slot: slip through on one side](#slot-slip-through-on-one-side)
- [Car park: land in the only free bay](#car-park-land-in-the-only-free-bay)
- [Traffic: over the truck](#traffic-over-the-truck)
- [Loop: all the way round](#loop-all-the-way-round)
- [Zigzag: between the pillars](#zigzag-between-the-pillars)
- [One brain for all levels](#one-brain-for-all-levels)
- [Course: everything in one drive](#course-everything-in-one-drive)
- [Afterwards: do the instructions work?](#afterwards-do-the-instructions-work)

## Groundwork

### 3DBall_s1

*2026-12-22 · [graphs](../results/installation-check/)*

- Hypothesis: the toolchain works end to end. A 3DBall app built from the command line connects to `mlagents-learn` and learns.
- The one change: none, this is the first run. It uses the bundled `config/ppo/3DBall.yaml` and one environment process.
- Pass mark, set before the run: mean cumulative reward rises steadily to at least 5x its first logged value, with no
  errors in the trainer or player logs, and an `.onnx` model is exported. (3DBall's maximum is 100 per episode.)
- Result: **pass.** Mean reward rose from 1.17 to 100.00, the maximum, over 500,479 steps in 3.2 minutes: about 2,550 steps/s
  with 12 agents in one process. It first reached 100 at 120,000 steps (51 s). From there on, over 32 logged points, it
  averaged 98.2 and dipped once to 83.3. No warnings or errors in the trainer or player logs. The exported `.onnx` loads in
  onnxruntime and has the `deterministic_continuous_actions` output that evaluation needs.
  Graph and data: [results](../results/installation-check/).
- Decision: the toolchain is good. Go on to the car.

### manoeuvres

*2026-12-22 · [graphs](../results/manoeuvres/)*

- Hypothesis: the car can physically do what the levels will ask, using only the 8 actions the brain will have, at its decision rate.
- The one change: none. This is not a training run: scripted pilots fly, and a separate judge measures the car at every physics step.
- Pass mark, set before the run: all 20 random starts of each manoeuvre pass.
  - Hover: within 0.25 m of 3 m height and 0.75 m of the start, under 8 degrees of tilt, for 5 s.
  - Wall: cross above a 4 m wall with wheels and body clear of it, then stay landed on the goal behind it for 1 s.
  - Roll: at least 350 degrees in the air, then settle upright for 1 s without the body touching.
  - Ceiling: hang from a 12 m ceiling on at least 3 wheels for 3 s, drive 5 m along it, then land upright without the body touching.
- Result: **pass, 80 of 80** (95% Wilson interval 95.4 to 100%). Each manoeuvre passed 20 of 20 (83.9 to 100%), in 6.5, 8.7, 5.4 and
  9.7 s on average. The ceiling took five attempts at the pilot, not at the physics: without braking, the launch speed must be right to
  within about 0.4 m/s, or one decision. Firing the thrusters while upside down slows the approach and makes it reliable.
  One check changed after the first full pass: "the body touched something" now ignores contacts that carry no force (see [decisions](decisions.md)).
  Every flight had already passed the older, stricter version. Graph, film and data: [results](../results/manoeuvres/).
- Also measured, in the tests: a scripted driver solves Drive from its hardest starts in 500 of 500 episodes (99.2 to 100%), in 5.8 s on
  average against a limit of 20 s. Drive is solvable by driving alone.
- Decision: the physics is good enough to train on. Go on to training.

### benchmark

*2026-12-22 · [graphs](../results/benchmark/)*

- What: not a hypothesis but a measurement. 19 short real trainings of Drive, 27 s each, to find the fastest stable setting. Nothing else heavy was running.
- Result, agent steps per second including learning ([results](../results/benchmark/)):

  | processes | 25 cars each | 50 | 100 | 200 |
  |---|---|---|---|---|
  | 1 | 4,900 | 5,120 | 4,870 | 4,620 |
  | 2 | 7,630 | 8,070 | 7,850 | 7,420 |
  | 4 | 9,820 | **10,790** | 10,660 | 9,700 |
  | 6 | 10,220 | 10,960 | 10,990 | 9,760 |

  Time scale 5, 10 or 20 makes no difference (10,770, 10,790, 10,660 with 4 x 100). `mps` is half as fast as `cpu` (5,550). Memory never passed 3 GB, swap stayed at 0.
- Before it, ML-Agents' message handling was replaced by a quicker one with the same results (`python/rocketcar/quick.py`): 4 x 50 went from about 5,100 to 10,800 steps/s.
- Decision: **4 processes of 50 cars, `cpu`, time scale 20.** Six processes are at most 2% faster, which is within the noise, and need a third more memory. The limit is now the
  trainer's single Python thread, so more cars would not help.

## Drive: stop inside a ring

### Drive_s1_10min

*2026-12-22 · [graphs](../results/runs/Drive_s1_10min/)*

- Hypothesis: with the plan's starting settings the car learns to drive to its goal within ten minutes at the easiest difficulty, and the run leaves behind all that the graphs of a run need.
- The one change: none, this is the first training of the car. Only the length differs from `configs/Drive.yaml`: 6.4M steps instead of 50M, so that the schedules run out within
  the ten minutes, and a checkpoint every 0.4M steps.
- Pass mark, set before the run: (1) all graphs of a run are drawn from this run's data alone, (2) no serious alert, (3) on 500 held-out easy starts the final brain succeeds at least
  half the time, and its 95% interval lies above that of the untrained brain. This is not the gate for Drive, which is 90% on the hardest difficulty.
- Result: **fail.** 6.2M steps in 10.5 minutes, about 10,100 steps/s. The final brain reached the goal in 0 of 500 held-out starts on each difficulty (95% interval 0 to 0.8%) and
  crashed in all 1,500. No checkpoint ever succeeded. (1) holds only in part: some graphs describe successes, and there are none. (2) holds. PPO itself looks healthy: KL below 0.03,
  explained variance up to 0.98. The alert "reward without success" fired after 2 minutes.
- Diagnosis: a scripted driver solves Drive in 500 of 500 starts, so the task can be done. The crowd view shows all cars leaping at the goal and piling up on it.
  The reward terms say why: the dive earns about 0.45 for progress, takes 3 s, and the crash costs 0.2, in total +0.2. Arriving safely and waiting there costs up to 0.42 more in time.
  **Crashing at the goal was the cheapest way to end the episode**, so parking was never discovered.
- Decision: keep the run as it is. Two different single changes can put the order right; try both.

### Drive_s1_10min_crash and Drive_s1_10min_time

*2026-12-22 · graphs: [Drive_s1_10min_crash](../results/runs/Drive_s1_10min_crash/), [Drive_s1_10min_time](../results/runs/Drive_s1_10min_time/)*

- Hypothesis: once a crash at the goal costs more than waiting there, the car keeps itself alive near the goal, happens to stop on it, and then learns to park.
- The one change from Drive_s1_10min, a different one in each run:
  - `_crash`: a crash costs 0.6 instead of 0.2. That is more than waiting for the whole time (0.5) and less than what the approach earns plus waiting (1.0), so trying still pays.
  - `_time`: the time penalty totals 0.1 instead of 0.5 over an episode. A crash still costs 0.2.
- Both run at the same time, with 6.4M steps each and seed 1, so their speed is not comparable with the benchmark.
- Pass mark, set before the runs: as for Drive_s1_10min. On 500 held-out easy starts the final brain succeeds at least half the time, and all graphs are drawn.
  If both pass, the one with more success on the hardest difficulty goes into `configs/rewards/Drive.json`.
- Result: **both fail the pass mark**, with 0 of 500 held-out successes on every difficulty (95% interval 0 to 0.8%). But the first half of the hypothesis holds.
  - `_crash`: the dive is gone. Crashes on held-out starts fell from 500 of 500 to 0 on easy, 7 on medium and 8 on hard. The car now stops a median 0.23 m from the goal (0.28 m on hard) and
    stands there at 0.00 m/s until the time is up: in 500 of 500 easy and 491 of 500 hard starts. It never counts as parked, because it balances on its rear wheels with the front rockets
    on. In the last 5 s, three or more wheels touch the ground 0.0% of the time.
  - `_time`: half cured. 218 of 500 easy starts still end in a crash. The cars that survive wait on their rear wheels in the same way.
- Decision: `crash` becomes -0.6 in `configs/rewards/Drive.json`: it cures the dive, the cheaper time does not. That departs from the plan's -0.1 to -0.3, see [decisions](decisions.md). The definition of
  success stays as it is. What is missing is a reason to put the wheels down: next run.

### Drive_s1_10min_landing

*2026-12-23 · [graphs](../results/runs/Drive_s1_10min_landing/)*

- Hypothesis: `Drive_s1_10min_crash` taught the car to stop at the goal and wait there, but balancing on its rear wheels with the front rockets on. Nothing in the reward changes when a
  wheel comes down, so PPO has nothing to follow. If each wheel on the ground at the goal is worth a little, the car sets itself down, and the success reward does the rest.
- The one change from `Drive_s1_10min_crash`: a new reward term, `landing`, worth 0.1. Each wheel standing within 2 m of the goal earns a quarter of it and gives it back when it lifts
  off, so hopping or driving through pays nothing. To keep all dense rewards within the success bonus, `progress` falls from 0.5 to 0.4. The definition of success is unchanged.
- What the weights make cheapest now, with everything at its best: parking +1.5, less the time it takes; waiting at the goal on four wheels 0.0; crashing at the goal about -0.3;
  never setting off -0.5. Parking is the best by far, and trying beats not trying.
- Pass mark, set before the run: as for Drive_s1_10min. (1) All graphs are drawn from this run's data alone. (2) No serious alert. (3) On 500 held-out easy starts the final
  brain succeeds at least half the time, and the interval lies above the untrained brain's.
- Result: **fail**, with 0 of 500 held-out successes on every difficulty (95% interval 0 to 0.8%). 500, 489 and 478 of them ran out of time (easy, medium, hard), 0, 10 and 20 crashed,
  0, 1 and 2 fell off. 6.40M steps in 11.3 minutes. The run was interrupted at 3.4M steps and went on ten hours later from the brain saved at 3.2M; the break does not count as time.
  From 5.6M steps on it ran at half speed, because I evaluated a checkpoint at the same time. (1) holds in part, as before, (2) holds.
  The car stops 0.23 m from the goal and stays on its two rear wheels, which is half of the landing reward. In the last 5 s of the easy test, three or more wheels are down 2.8% of the time.
- Diagnosis: the trace of a single episode shows its nose rocking up and down every 1.5 s. Whenever the front wheels come near the ground, the brain fires the front rockets. It learnt that
  while touching the ground still meant crashing, and 0.05 more for two more wheels does not undo it. Success would, but it never happens. So I measured how often **luck** finds it, without any
  training: cars that explore as in training, started within 4 m of the goal, half of them inside the ring.

  | Who drives | Parked |
  |---|---|
  | this run's brains after 0, 0.8, 1.6, 2.4, 4.0 and 6.4M steps, with their exploration noise | 0 of 1,838 |
  | an untrained brain, thrust squared: a quarter at 0 | 1 of 341 |
  | an untrained brain, rockets as until now: half power at 0 | 0 of 400 |
  | an untrained brain, rockets off at 0 and below | 93 of 400 (95% interval 19 to 28%) |
  | nobody, hands off (to check the measurement) | 227 of 400 |

  The last three rows are from `make luck` ([results](../results/luck/)), where every car plays the same number of episodes. The first two are from a quicker first version that counted whatever ended
  within 20 s.

  **The controls are the cause, not the reward.** A brain without an opinion answers 0, and that fired every rocket at half power: 0.9 times the car's weight of lift and half a g forward. An
  untrained car had three wheels on the ground 4% of the time. Parking could not be discovered, whatever it paid.
- Decision: the landing reward goes back to 0. The rockets change, see [decisions](decisions.md). Brains trained before do not fit the new controls; their runs keep their own app, so they can still be evaluated.

### Drive_s1_10min_rocketsoff

*2026-12-23 · [graphs](../results/runs/Drive_s1_10min_rocketsoff/)*

- Hypothesis: if a rocket fires only on a positive command, a car that has stopped stands on four wheels without having to learn it. `Drive_s1_10min_crash` already stopped a median 0.23 m from the
  goal at 0.00 m/s, and failed only because its front rockets held the nose up. So this run finds success as soon as it can stop at the goal, and then learns to do it every time.
- The one change from `Drive_s1_10min_crash`: the thrust of the five rockets is `max(0, a)` instead of `(a + 1) / 2`. Rewards, starts, network and length are the same. No landing reward, and no
  training starts close to the goal.
- What the weights make cheapest, with everything at its best: parking +1.5, less the time it takes; waiting at the goal 0.0; crashing at the goal about -0.2; never setting off -0.5;
  driving off the edge -1 or worse. Parking is the best by far, and trying beats not trying.
- Known price: hovering now needs +0.56 on all four corner rockets instead of +0.11, so flying is harder to discover. Drive does not need it. Wall does, and its reward will have to lead there.
- Pass mark, set before the run: as for Drive_s1_10min. (1) All graphs are drawn from this run's data alone. (2) No serious alert. (3) On 500 held-out easy starts the final
  brain succeeds at least half the time, and the interval lies above the untrained brain's.
- This is the fifth attempt on Drive. If it fails, work on Drive stops here until the owner has decided how to go on.
- Result: **pass.** The final brain parks in 490, 473 and 453 of 500 held-out starts on easy, medium and hard: 98.0% (95% interval 96.4 to 98.9), 94.6% (92.3 to 96.3) and 90.6% (87.7 to 92.9).
  The untrained brain parked in 0 of 100 on each. (1) All graphs are drawn, those that describe successes for the first time. (2) No alert. 6.40M steps in 10.5 minutes, about 10,400 steps/s.
  The first successes came within 0.15M steps. The difficulty began to rise at 2.15M and was at its hardest from 3.3M on, after about five and a half minutes.
  The comparison with `Drive_s1_10min_crash`, which differs only in the controls: [`ablation_controls`](../results/comparisons/ablation_controls.png).
- How it drives: on its wheels, and to the goal either way round. In the traced episodes it set off in reverse in 40 of 40 cases with the goal behind it, and forwards in 57 of 57 with the goal in front.
  Setting off forwards it adds about half thrust of the main rocket. The corner rockets stay practically off, at 1 to 2% on average. The hardest starts take it a median 5.5 s. It never takes off.
- What it still gets wrong: 83 of the 84 failures are one and the same. The car stops too early and stands 2.02 to 2.78 m from the middle of the goal until the time is up; 2 m are allowed. The other car
  drove off the edge. The same flaw makes held-out success on hard jump between 73 and 98% from one checkpoint to the next: from 3.2M steps on, 115 of the 122 failures there stopped short as well.
- Why training does not see it: the exploration noise nudges the car in. On the same starts, but with the noise of training, the brain parks in 500 of 500 on hard and 495 of 500 on medium
  (`make eval RUN=Drive_s1_10min_rocketsoff ARGS='--only noise'`, a diagnosis; the official test stays without noise). On easy the noise changes nothing, 490 of 500: those 10 began 8.1 to 8.5 m from
  the goal, the closest starts there are, and drove 20 to 33 m without getting in. That is a second, rarer flaw.
- Decision: the new controls stay. The result meets the 90% of Drive's gate, but only just, with one seed, and with an interval that reaches below it. It has to be confirmed with three seeds. First idea there:
  train longer, so that the noise shrinks while the car still learns. The entropy ended at 1.32, close to the 1.42 it starts with.

### Why the car stops short

*2026-12-23 · no training*

- What the brain does there: in the 7 traced failures of `Drive_s1_10min_rocketsoff` the car stands perfectly still, because its commands cancel. In five of them it holds 2 to 4% of reverse throttle against
  1 to 2% of the main rocket, in two both are exactly 0. So the brain is sure that it has parked, only 6 to 47 cm too early. Nothing pushes it on, except the noise in training.
- Would less noise in training show it the mistake, and so would training for longer be enough? The final brain on the same 500 hard starts, with its own noise made smaller:

  | Share of its training noise | 0 | 5% | 10% | 20% | 35% | 100% |
  |---|---|---|---|---|---|---|
  | Parked, of 500 | 453 | 455 | 456 | 474 | 490 | 498 |

  No: the noise would have to fall below about a third, and it fell by only a tenth in the whole run. **That refutes the first idea of the last entry, before it cost a run.**
- What the reward makes cheapest: any place inside the ring pays the same, and driving a metre deeper earns 0.02 of progress but costs about half a second, worth 0.05. So the brain aims for the near edge
  of the ring (it parks a median 1.21 m from the middle on hard), and an error of half a metre lands it outside. The goal's position is not the problem: the brain sees it with sub-metre resolution.
- Cure to try: make the middle worth reaching. The definition of success stays as it is.

### Drive_s1_10min_centre

*2026-12-23 · [graphs](../results/runs/Drive_s1_10min_centre/)*

- Hypothesis: if parking in the middle of the ring pays more than parking at its edge, the brain aims for the middle. Then errors of half a metre stay inside the ring, and the test without noise is as good
  as training.
- The one change from `Drive_s1_10min_rocketsoff`: a new reward term, `centre`, with weight 0.3. It is paid together with success: all of it in the middle of the ring, nothing at its edge.
- What the weights make cheapest now: parking in the middle +1.8, less the time it takes; at the edge +1.5. Nothing else changes, because the new term is only paid with success, and success ends the episode.
- Pass mark, set before the run, on 500 held-out starts of the hardest difficulty: (1) at least 90% success, Drive's gate. (2) The 95% interval lies above the parent's 90.6%. (3) The cars park nearer to
  the middle than the parent's median of 1.21 m.
- Four trainings on Drive have failed so far. If this one misses the gate, it is the fifth, and work on Drive stops until the owner has decided how to go on.
- Result: **pass** on all three marks. The final brain parks in 500 of 500 held-out starts on easy, medium and hard alike: 100% (95% interval 99.2 to 100), so (1) and (2) hold. (3) On hard it parks a median
  0.45 m from the middle, the parent 1.21 m; its farthest car stands at 1.15 m, the parent's at 2.00 m. No alert. 6.40M steps in 15.3 minutes, with a second training beside it.
  From 2.8M steps to the end, held-out success on hard stays at 99 of 100. The parent's went up and down between 73 and 98. Graph: [`ablation_centre`](../results/comparisons/ablation_centre.png).
- What it still gets wrong: the one failure in 100 is the same start in every checkpoint. The car begins 4.8 m from the edge and facing it, with the goal 36 m away behind it on the right. It turns where it should
  back up, and drives off the edge after 2.6 s. None of the 500 final starts is like that.
- What one run cannot tell: `Drive_s1_10min_approach` did without the new term and reached 500 of 500 as well. So some of the parent's 47 failures may have been that run's bad luck. What surely comes from the
  new term is the margin: without it, the farthest car of `Drive_s1_10min_approach` stopped 1.99 m from the middle, one centimetre inside the ring.
- Decision: `centre` is 0.3 on Drive from now on. The three seeds are trained with it.

### Drive_s1_10min_approach

*2026-12-23 · the reward ablation of the plan · [graphs](../results/runs/Drive_s1_10min_approach/)*

- Hypothesis: paid for approaching but never charged for driving away, the car learns to shuttle back and forth or to circle, as in the video. Its reward climbs above 1.5, the most that an honest episode can
  earn, while held-out success stays below that of `Drive_s1_10min_rocketsoff`.
- The one change from `Drive_s1_10min_rocketsoff`: `progress` falls from 0.5 to 0, and `approach`, the same reward without the charge for driving away, rises from 0 to 0.5.
- This run is meant to fail, so it does not count as an attempt at the level. It runs at the same time as `Drive_s1_10min_centre`, so both are slower than alone: compare them by steps, not by minutes.
- What would show it: reward and success side by side (`ablation_reward`), and the alert "reward without success".
- Result: **the hypothesis is wrong.** The car neither shuttles nor circles. It parks in 500 of 500 held-out starts on easy, medium and hard (99.2 to 100%), and drives only 3% further than the straight line.
  Its reward never rises above 1.33 in a summary, and there is no alert. 6.40M steps in 15.3 minutes, with a second training beside it.
- Why: the sum I left out. PPO discounts what comes later, here by half every 8 s, and the reward is a share of the distance at the start. An estimate from the car's speed and grip, for driving to the goal and
  then round it on the best circle until the time is up:

  | Weight of `approach` | 0.5 | 1 | 2 | 4 |
  |---|---|---|---|---|
  | Circling pays, compared with parking, on easy (11 m to the goal) | 1.4 times | 2.2 times | 2.8 times | 3.3 times |
  | on hard (23 m to the goal) | 0.8 times | 1.3 times | 1.7 times | 2.0 times |

  So at the usual weight cheating pays a little more on easy starts and less on hard ones, and the car learnt to park before it found out. A dense reward that stays small next to the bonus for success does no harm
  here, even if it can be cheated.
- Decision: one more pair at four times the weight, `Drive_s1_10min_signed4` and `Drive_s1_10min_approach4`. The plan asks to see this failure, and there cheating pays clearly more on every difficulty.

### Drive_s1, Drive_s2, Drive_s3

*2026-12-23 · the three seeds · graphs: [Drive_s1](../results/runs/Drive_s1/), [Drive_s2](../results/runs/Drive_s2/), [Drive_s3](../results/runs/Drive_s3/)*

- Hypothesis: the result of `Drive_s1_10min_centre` does not depend on the seed. Each of three seeds passes Drive's gate.
- Settings: those of `Drive_s1_10min_centre`, which are now the ones in `configs/`. The seed changes the first weights of the network, the exploration and the starts in training.
- Why not longer: held-out success on hard did not rise after 2.8M of the 6.4M steps, and the plan says to stop then.
- Seeds 2 and 3 run side by side. Seed 1 has the computer to itself, so that the minutes in its film are true.
- Pass mark, set before the runs: each of the three final brains parks in at least 90% of 500 held-out starts of the hardest difficulty. All three are reported, whatever they show.
- Result: **pass, all three.** 500 held-out starts for each brain and difficulty, in brackets the 95% interval on hard:

  | Run | Easy | Medium | Hard | Every checkpoint above the gate since | Time |
  |---|---|---|---|---|---|
  | `Drive_s1` | 499 | 499 | 500 (99.2 to 100%) | 2.4M steps | 9.9 min, alone |
  | `Drive_s2` | 499 | 499 | 500 (99.2 to 100%) | 2.4M steps | 14.8 min, side by side |
  | `Drive_s3` | 498 | 500 | 498 (98.6 to 99.9%) | 3.2M steps | 14.9 min, side by side |

  No alert. The curves of all three look alike: first the cars stop driving off the edge, then they wait and park now and then, and from about 1.5M steps on they learn to park every time.
- What still goes wrong: 8 of these 4,500 drives. Four cars stopped 2.2 to 2.7 m from the middle and waited there, all of them on easy, with the goal 8.3 to 9.2 m away. Four drove off the edge, and all of them had
  started within 6 m of one.
- Where exactly, with ten times as many drives (`make eval RUN=<id> ARGS='--only more'`, a diagnosis, not the gate): on 15,000 further hard starts the three brains park 99.69% of the time (95% interval 99.59 to
  99.77%), and 46 drives fail. In 28 the car drives off the edge, and in 7 it hangs there, half over it. The other 11 stop just short of a goal that is close, 8 to 9.5 m away. The nearer to an edge a drive begins, the more
  often it fails: 18 of 1,332 (1.4%) at 4 to 5 m, but 12 of 9,840 (0.1%) beyond 8 m. The car turns with a radius of about 4 m, so there it has to back up, and it does not always do so.
- Decision: **Drive is passed.** The next level starts from `Drive_s1`.

### Drive_s1_10min_signed4, Drive_s1_10min_approach4

*2026-12-23 · the reward ablation again · graphs: [Drive_s1_10min_signed4](../results/runs/Drive_s1_10min_signed4/), [Drive_s1_10min_approach4](../results/runs/Drive_s1_10min_approach4/)*

- Hypothesis: at four times the weight, cheating pays 1.7 to 2.8 times as much as parking. The car that is only paid for approaching finds out, and shuttles or circles instead of parking. The other one, which is
  charged for driving away, parks as before.
- The two differ in one thing: `approach4` earns 2.0 for approaching, `signed4` earns the same but gives it back when it drives away. All else is as in `Drive_s1_10min_rocketsoff`, so `centre` is 0 in both.
- Both break the rule that dense rewards never add up to more than success. That is the point of the test, and neither goes into `configs/`. They are meant for the comparison, so they do not count as attempts.
- The failure counts as shown if a summary of the reward of `approach4` rises above 3.0, the most that an honest episode can earn, while its held-out success on hard stays below that of `signed4`, with intervals
  that do not overlap. If it parks again, that is the result, and there is no third try.
- Result: **the failure of the video, as clear as can be.** The reward of `approach4` rises to 10.2, and its final brain parks in 0 of 500 held-out starts on easy, medium and hard alike (95% interval 0 to 0.8%).
  `signed4` earns up to 2.76 and parks in 499, 500 and 499 of 500 (on hard 99.8%, 98.9 to 100%). 6.40M steps each in 15.9 minutes, side by side.
- What the cheating car does: it shuttles. In its 20 s it crosses the goal a median of 4 times, turns back as often, and covers 129 m on hard, where the straight line is 24 m. 94 of the 1,500 drives end over the edge.
  Graph: [`ablation_reward`](../results/comparisons/ablation_reward.png). Film: [`Drive_s1_10min_approach4`](../results/runs/Drive_s1_10min_approach4/learning.mp4).
- It had learnt better: up to 0.95M steps it parked in up to 24% of its episodes, like its twin. Then it found the shuttle, and from 1.2M steps on no checkpoint parks even once. Because it never succeeds, the
  difficulty stays at its easiest, where cheating pays most.
- The alert "reward without success" went off after 4.6 minutes, at 1.4M steps. None of the runs that park has ever raised it.
- Decision: signed progress stays, as the plan demands. Where a dense reward could be cheated, its weight must stay small next to success, or it will be.
- Found on the way: the test had paid every drive by the weights inside the app, not by the run's own. That made the reward columns of `eval_*.csv` wrong for the seven runs with changed weights: `time`, `crash`,
  `landing`, `centre`, `approach`, `signed4` and `approach4`. No graph uses them, and success, times and distances do not depend on them. Now the test uses the run's weights. The seven were tested again, and
  every other column came out the same.

## Wall: jump the wall

### Before the first run

*2026-12-23*

- **Can it be done?** Yes. A scripted pilot with the brain's own controls jumps the 4 m wall and parks from 500 of 500 of the hardest starts (95% interval 99.2 to 100%), in 9.7 s on average.
- **Does luck ever find it?** No. A new brain and the one from Drive, both as random as in training, get over even the lowest wall (1 m) in 0 of 400 tries each (0 to 1.0%). None ever leaves the ground: a rocket is off
  at 0, and all four corner rockets have to push with 56% on average before the car lifts. Graph: [`over_the_wall_by_luck`](../results/luck/over_the_wall_by_luck.png) (`make luck LEVEL=Wall`).
- So 70% of the training episodes are practice: they start somewhere along a good flight (rolling up to the wall, climbing, above it, coming down), or a quarter of them close to the goal, as on Drive. From there
  luck gets over the wall in 49 of 131 tries with a new brain and in 47 of 130 with Drive's, and parks in 21 and 103 of 400. Practice counts neither for the difficulty nor in the graphs, and tests never contain any.
- **What does the reward make cheapest?** On top of Drive's rewards the plan asks for height near the wall (0.3, paid once, up to a metre above it), a cost for every moment on the start side (0.3 for all 20 s) and one for
  going round (1). The start side is also why tipping over now costs 0.6 instead of 0.5: it has to stay dearer than waiting. Worth from the wall on, discounted as PPO does it:

  | Park | Get over, then wait | Climb and come down again | Climb to the top and crash | Wait | Tip over | Crash | Fall, go round |
  |---|---|---|---|---|---|---|---|
  | 0.60 | -0.06 | -0.22 | -0.37 | -0.48 | -0.58 | -0.60 | -1.00 |

  Every step on the way is better than staying, a failed attempt is better than none, and giving up is worst. A test guards this order.
- **What would cheating pay?** Height is paid only for a new record, and progress is signed. Hovering at the wall, hopping, and flying to and fro all pay less than parking.
- One doubt: Drive's brain scales its inputs by what it met on a flat floor. Heights above 0.35 m and tilts above 6 degrees are all the same to it, until the scaling has adapted to Wall.

### Wall_s1, Wall_s1_scratch

*2026-12-23 · the first attempt, and what Drive's brain is worth · graphs: [Wall_s1](../results/runs/Wall_s1/), [Wall_s1_scratch](../results/runs/Wall_s1_scratch/)*

- Hypothesis 1: with practice on the way, the car learns to fly, and `Wall_s1`, which starts from `Drive_s1`, passes the gate: at least 80% of 500 held-out starts on the hardest difficulty (a wall of 4 m).
- Hypothesis 2: Drive's brain saves time. `Wall_s1_scratch` differs only in starting from nothing. It has to learn driving and parking as well, so it reaches 80% later, or not at all.
- Both: `configs/Wall.yaml`, seed 1, 19.2M steps, side by side, so that both have the same speed. Transfer counts as helpful if the brain from Drive reaches 80% on hard in fewer steps. Graph: [`transfer_benefit`](../results/comparisons/transfer_benefit.png).
- Result 1: **pass, at the first attempt.** 500 held-out starts for each brain and difficulty, in brackets the 95% interval. 19.2M steps each in 56 minutes, side by side.

  | Run | Easy (1 m) | Medium | Hard (4 m) | Gets over the wall in half of its drives after | Highest wall in training after |
  |---|---|---|---|---|---|
  | `Wall_s1` | 456 (88.4 to 93.4%) | 478 (93.4 to 97.1%) | **497 (98.3 to 99.8%)** | 5.15M steps | 7.90M steps |
  | `Wall_s1_scratch` | 500 (99.2 to 100%) | 500 (99.2 to 100%) | **490 (96.4 to 98.9%)** | 5.40M steps | 8.20M steps |

- Result 2: **not confirmed.** Of the brains saved every 0.8M steps, the first one above 80% on hard is that of 8.0M steps in both runs (94 and 83 of 100). In training the brain from Drive is ahead by 0.25M to 0.45M steps,
  out of about 5M that nothing seems to happen in. With one run each that can be chance. The hard part of Wall is flying, and Drive's brain knows nothing about it.
- But it forgot nothing. On 100 hard starts of Drive the brain that came from Drive still parks 99 times, and the one from scratch, which has never seen that level, 90 times ([`retention_matrix`](../results/comparisons/retention_matrix.png)).
- How it was learnt: backwards ([`learnt_backwards`](../results/runs/Wall_s1/learnt_backwards.png)). First the last metres, then coming down behind the wall, then from above it, then from the climb. For 4.75M steps nothing shows on the usual starts: the cars
  drive up to the wall and wait there, exactly as in the video. Then success goes from 5% to 80% within 0.65M steps.
- What still goes wrong on hard: 3 and 10 drives of 500, and all 13 the same way. The goal lies close behind the wall, the car sinks too early, and its tail hits the top edge of the wall.
- **What it unlearnt.** On the lowest wall `Wall_s1` parked from 100 of 100 starts after 6.4M steps, from 53 after 9.6M, and from 456 of 500 at the end. All 44 failures are cars that flew over the wall and stopped beside the
  ring, 2.0 to 5.8 m from its middle. Since 7.9M steps it had met nothing but the highest wall, and there a flight ends elsewhere. `Wall_s1_scratch` trained the same way and lost nothing, so this can happen but need not.
- The alert "reward without success" went off once, 4 minutes into `Wall_s1`: false. The reward rose a little because the cars stopped crashing, long before they learnt to take off.
- Decision: **Wall is passed.** Roll starts from `Wall_s1`, because one brain has to learn every level in the end and this is the one that can still do Drive. If the next level also loses its easy end, some of its training drives
  should get an easier difficulty than the current one. That is one change for a run of its own.

## Roll: jump the wall with one full roll

### Before the first run

*2026-12-23*

- **Can it be done?** Yes. A scripted pilot with the brain's own controls jumps the 4 m wall with a full roll and parks from 500 of 500 of the hardest starts (95% interval 99.2 to 100%), in 9.6 s on average.
  Upside down no rocket can hold the car up, so it shoots up at 7.5 m/s before the wall and rolls while it flies on like a thrown stone.
- **What counts?** Parking as on Wall, and before it one full roll (335 degrees or more) in the flight over the wall, ended on the wheels, without the body touching anything on the way. A car that parks
  without the roll has not finished.
- **Practice.** 70% of the training episodes start further on, as on Wall: half of those somewhere in the roll, a sixth on the climb, a third behind the wall with the roll done. The pilot can still finish 89 to 100%
  of them, depending on the part of the way, so they are worth learning from.
- **Luck.** Wall's brain (after 6.4M steps, with the noise of training, on the lowest wall) finishes the roll in 42% and parks in 19% of 178 practice starts from just behind the wall, and does neither from before it.
  From its usual starts it flew over the wall in 500 of 500 tries and never rolled.
- **What does the reward make cheapest?** Worth from the wall on, discounted: park after a roll 0.52, fly over without one and wait -0.15, climb and come down again -0.30, wait -0.48, crash -0.60. From above the
  wall: roll, land and park 0.74, no roll -0.30, roll and crash -0.57. So rolling pays as soon as 21% of the rolls succeed.

### Roll_s1_first, Roll_s1_patience

*2026-12-23 · graphs: [Roll_s1_first](../results/runs/Roll_s1_first/), [Roll_s1_patience](../results/runs/Roll_s1_patience/)*

- Hypothesis 1: starting from the brain that passed Wall and with practice in the middle of the roll, the car learns the roll backwards, as it learnt the jump. `Roll_s1_first` passes the gate: at least 80% of 500
  held-out starts on the hardest difficulty.
- Hypothesis 2: cutting off episodes that get nowhere saves steps. On Wall two thirds of all steps went to cars that stood in front of the wall and waited. On Roll a car that has parked without a roll waits about 12 s
  for its time to run out. In `Roll_s1_patience` training ends an episode in which nothing has got better for 3 s; the trainer counts that as time run out, not as an end. Nothing else differs. It should reach
  80% on hard in fewer steps.
- Both: `configs/Roll.yaml`, seed 1, from `Wall_s1`, 19.2M steps, side by side.
- Result: **both failed** (attempts 1 and 2). I stopped them after 8.9M and 8.7M steps. The last brains solve 0 of 500 held-out starts on every difficulty (95% interval 0 to 0.8%) and do not finish a single roll.
- They did learn backwards at first. With the noise of training, on the lowest wall, from practice starts in the middle of the roll (`Roll_s1_first`, 53 to 106 drives for each number; graph [`roll_fronts`](../results/runs/Roll_s1_first/roll_fronts.png), made with
  `make eval ARGS='--only tries'`):

  | Already turned at the start | Tries to finish the roll after 1.6M, 3.2M, 4.8M, 8.0M steps | Finishes it and parks |
  |---|---|---|
  | 105 to 120 degrees | 100, 100, 100, 100% | 2, 49, 72, 92% |
  | 90 to 105 degrees | 100, 100, 100, 100% | 2, 26, 50, 74% |
  | 75 to 90 degrees | 100, 95, 98, 94% | 0, 3, 22, 31% |
  | 60 to 75 degrees | 87, 73, 71, 61% | 0, 0, 1, 5% |
  | 45 to 60 degrees | 53, 27, 19, 10% | 0, 0, 0, 0% |
  | 30 to 45 degrees | 6, 0, 4, 1% | 0, 0, 0, 0% |

- **Diagnosis (only half right, see the next entry): they unlearnt trying before they could learn to succeed.** Two fronts move towards each other. The cars manage the roll from ever further back, and at the same time they stop trying it from further on. The
  reason is the price of a failure. Measured on real drives and discounted, a failed roll was worth 0.3 to 0.4 less than flying on without one, so trying paid only from 17 to 26% success on. Below that the car learns
  not to try, and what it does not try it cannot learn. This is the video's lesson once more: too dear a crash, and nobody tries.
- Hypothesis 2, patience: **not confirmed.** At the same number of steps `Roll_s1_patience` was no better at finishing the roll (32% against 50% from 90 to 105 degrees after 4.8M steps), and it stopped trying sooner (4% against 71%
  from 60 to 75 degrees).
- What my table before the first run showed, and I did not take seriously enough: "rolling pays as soon as 21% of the rolls succeed" also means that it does not pay before.

### Roll_s1_crash, Roll_s1_crash_late

*2026-12-23 · graphs: [Roll_s1_crash](../results/runs/Roll_s1_crash/), [Roll_s1_crash_late](../results/runs/Roll_s1_crash_late/)*

- The one change: a failed attempt costs 0.2 instead of 0.6, whether it ends in a crash or on the roof. That is within the plan's range for a crash (0.1 to 0.3). On real drives trying then pays from 0 to 8% success on.
- Is anything bad now cheaper than trying? Not on the way to the wall: this brain can already fly over it, and that is worth 0.12, against -0.15 for driving into the wall and -0.43 for waiting in front of it. After a
  landing without a roll, crashing on purpose would be 0.08 cheaper than waiting for the end. That costs nothing that matters, because such a drive has failed already. On Drive and Wall the crash stays at 0.6.
- Hypothesis 1: `Roll_s1_crash`, which otherwise repeats `Roll_s1_first`, does not stop trying, so the success front reaches the beginning of the roll, and the car passes the gate: at least 80% of 500 held-out hard starts.
- Hypothesis 2: `Roll_s1_crash_late` starts from the last brain of `Roll_s1_first`, which can finish the roll once a quarter of it is done but has got used to not trying. It overcomes that habit and gets there in fewer steps.
- Both: `configs/Roll.yaml` with `--reward crash=-0.2 flipped=-0.2`, seed 1, 19.2M steps, side by side. Attempts 3 and 4.
- Result: **both failed.** Stopped by hand after 9.8M steps each. 0 of 500 held-out starts on every difficulty (95% interval 0 to 0.8%), not a single full roll. Hypothesis 1 is wrong: after 8.0M steps `Roll_s1_crash` tries in 8% of
  the drives from 45 to 60 degrees, as few as attempt 1 (10%), and parks less often than attempt 1 did (52% from 90 to 105 degrees, against 74%). Hypothesis 2 is wrong as well: in another 8.0M steps `Roll_s1_crash_late` got only
  one step further, to 39% from 60 to 75 degrees and 3% from 45 to 60.
- So the price of a crash was not what kept the cars from trying. The answer came from asking the critic, the part of the trainer that estimates what a situation is worth. In `Roll_s1_crash` after 5.6M steps, for cars
  that are upright in the air 3 to 9 m behind the wall:

  | The car | The critic says | It was worth |
  |---|---|---|
  | has not rolled (405 cars) | +0.41 | -0.17 |
  | has rolled (179 cars) | +0.72 | +1.24 |

  (`make critic RUN=Roll_s1_crash`)
- **Diagnosis: the car cannot see whether it has rolled.** A full turn ends exactly as it began, and the 89 inputs said nothing about it. So the critic puts both cars somewhere in between. If a failure costs 0.2, a car that
  goes by these estimates should try the roll only from about 66% success on. By what the cars really earned 2% would do. No price for a crash can repair that.
- This is a mistake in the design of my level, not in PPO: whatever decides about success has to be visible. All other levels were checked for it. Their goals change with every stage, and the brain sees the goal.
- The crash goes back to 0.6 in `configs/`, where it had stayed all along: 0.2 has won nothing.

### Roll_s1

*2026-12-23 · attempt 5 · [graphs](../results/runs/Roll_s1/)*

- The one change from `Roll_s1_crash`: the car can see whether its roll still lies ahead. The three inputs for "where the roof should point next" stay 0 until it has been upside down in this flight, then they point up, as on
  every other level. Still 89 inputs, no new reward, and the same rules for success. A failed attempt still costs 0.2: now that the critic can tell the two cars apart, trying should pay from the start.
- It has the computer to itself, so it gets 28.8M steps instead of 19.2M in less time. The comparison with attempt 3 is therefore made at equal numbers of steps.
- Does it upset the brain from Wall, which has always seen that input point up? Somewhat: with the noise of training it still gets over the lowest wall in 87% of its usual starts (100% before) and crashes in 42% (1% before). It
  has to get used to that first. Letting the input point down instead of 0 was worse: 48% over the wall, 78% crashes. Luck finishes the roll equally often with all three (0% with less than a third of it done).
- Hypothesis: the cars go on trying, and the success front reaches the beginning of the roll within 8M steps. The final brain passes the gate: at least 80% of 500 held-out starts on the hardest difficulty.
- If it fails, that is the fifth failed attempt, and I stop and ask.
- Result: **passed.** 500 of 500 held-out starts on hard (100%, 95% interval 99.2 to 100%), 500 of 500 on medium, 498 of 500 on easy (99.6%, 98.6 to 99.9%). 28.8M steps in 73 minutes. Every one of the 1,498 successes turned over by
  at least 345 degrees.
- The critic is right now. After 5.6M steps, for the same kind of cars as above: not rolled (2,384 cars) it says -0.11 and they were worth -0.10; rolled (399 cars) it says +1.41 and they were worth +1.41.
  Graph: [`ablation_roll_seen`](../results/comparisons/ablation_roll_seen.png).
- The cars go on trying, as the hypothesis says: after 8.0M steps 98 to 100% try from every part of the roll, where attempt 3 tried in 8% of the drives from 45 to 60 degrees. The success front, where half of the drives
  park, goes back steadily: from about 95 degrees after 3.2M steps to about 10 degrees after 9.6M, 13 degrees in a million steps. So it reaches the beginning of the roll after 10 to 11M steps, **not after 8M as the hypothesis says**. Graph: [`ablation_failure`](../results/comparisons/ablation_failure.png).
- From outside it looked like a failure until shortly before the end: from 4.5M to 13.9M steps nearly every usual start crashed, and the alert "reward without success" went off. Then success went from 5% to 90% within 0.45M steps, and the wall
  was at its full height 2M steps later. Without the diagnosis by parts of the roll I would have stopped this run.
- What it cost: this brain parks on Drive from 86 of 100 hard starts and on Wall from 49 of 100, where the brain it started from managed 99 and 99 ([`retention_matrix`](../results/comparisons/retention_matrix.png)). On Wall it mostly crashes. There it sees from the
  start what it only knows from after a finished roll. The final car needs one brain for everything, so the old levels will have to be practised along with the new ones at some point.

### Roll_s1_dear

*2026-12-23 · does a visible roll need a cheap crash? · [graphs](../results/runs/Roll_s1_dear/)*

- The one change from `Roll_s1`: a crash and staying on the roof cost 0.6 again, as in `configs/rewards/Roll.json`. Same parent, seed and 28.8M steps, side by side with other runs.
- Why: attempt 3 showed that a cheap crash alone does not help. This shows whether the visible roll does it alone. If so, the dearer crash stays: at 0.2 giving up in front of the wall (-0.2) is cheaper than waiting there
  (-0.48), and on Drive a brain learnt to dive for just that reason.
- Hypothesis: it learns the roll as well, but later, because with 0.6 rolling pays only from about 21% success on instead of about 8%. The final brain passes the gate too.
- Result: **as the hypothesis says.** 481 of 500 held-out starts on hard (96.2%, 95% interval 94.1 to 97.6%), 494 of 500 on medium, 489 of 500 on easy. 28.8M steps in 76.5 minutes beside other runs.
- It was late: usual starts reached 90% success after about 27M steps, where `Roll_s1` needed 14M, and the wall had only just grown to 3.4 m when the training ended. For 26M steps nearly every usual start stood still and waited,
  because a try cost too much. One run of each, so the factor of two is not exact.
- Decision: seeing the roll is what made Roll possible, and the price of a crash only decides how soon the cars dare to try. As laid down beforehand, 0.6 stays in `configs/rewards/Roll.json`. Whoever is in a hurry uses
  `--reward crash=-0.2 flipped=-0.2`. Both runs needed more than the 19.2M steps in `configs/Roll.yaml`, so it now says 28.8M.
- For the levels to come: a crash costs 0.25 to 0.35 there, dearer than waiting and cheap enough to try.

## Ceiling: stick to it upside down

### Ceiling_s1

*2026-12-23 · the ceiling · [graphs](../results/runs/Ceiling_s1/)*

- Ceiling is new: take off, roll over, stick to the ceiling 12 m up, touch the marker on it, let go, roll back, land in the ring. 30 s for all of it; the scripted pilot needs 14 s and solves 493 of 500 hard starts.
- Before the run: does luck ever get there? From the usual starts never (0 of 400 touch the marker, with a new brain and with the one from Roll). From practice starts it does, see [`on_the_ceiling_by_luck`](../results/luck/on_the_ceiling_by_luck.png)
  (`make luck LEVEL=Ceiling`). So 70% of the training drives start further on, along the whole way.
- What the reward makes cheapest, from take-off on and discounted: park 0.88, stay at the marker for ever 0.30, hang before it 0.26, let go and crash 0.27, wait on the floor -0.20, miss the ceiling and crash -0.24. So letting
  go pays from 6% success on and taking off from 4%. The danger is a car that hangs on the ceiling for ever, but parking is worth almost three times as much. A test guards this order.
- Can the brain see everything that decides about success? Yes: which goal comes next, on which side of the car its surface is, and how many wheels touch. That was the mistake of the first four attempts on Roll.
- Hypothesis: the way is learnt backwards again, first the landing, last the take-off, and the usual starts begin to succeed after 10M to 25M steps. The final brain passes the gate: at least 80% of 500 held-out starts on the
  hardest difficulty.
- `configs/Ceiling.yaml`, seed 1, from `Roll_s1`, 40M steps because a drive takes twice as long as on Roll; at first side by side with `Roll_s1_dear`.
- Result: **passed at the first attempt**, 108 minutes. The way was learnt backwards, as expected: practice starts succeed in 87% after 15M steps, and the usual starts in 5% after 20.95M, 50% after 21.50M and 90% after 22.60M. The
  hardest difficulty is reached at 24.70M.
- But my check was too easy. By it the final brain passes with 500 of 500 hard starts, and the drives show how: it taps the ceiling for a quarter of a second in flight (median 0.24 s) and falls off again at 7 m/s. The plan asks it to stick to
  the ceiling and drive to the marker. The marker now counts only after a second on the ceiling without a break, and all brains of this run were judged again (`--judge-by-today`).
- Result by the strict check: **500 of 500 hard starts** (95% interval 99.2 to 100%), medium 500, easy 500 of 500, without further training. The car now brakes to a standstill beside the marker within 3 m, hangs for 1.1 s, and lets go. Not one of the
  15,600 drives of the saved brains ends differently from before: every failure happens before the marker. So the learning curve is the same by both checks.
- Decision: Ceiling is done, no second run. The scripted pilot was not affected (493 of 500 before and after): it had always stuck and driven.
- Lesson: look at how a brain passes before believing that it did. A perfect score by a check that is too easy looks just like a perfect score.

## Hole: fly through it

### Hole_s1

*2026-12-23 · the hole · [graphs](../results/runs/Hole_s1/)*

- Hole is new: fly through a hole in a wall 13 m high and land in the ring behind it. The middle of the hole is 5 m up. It shrinks from 9 x 6 m to 3.4 x 2.4 m; a car is 1.86 m wide and 0.96 m high. 25 s for all of it; the
  scripted pilot needs 12 s and solves 500 of 500 hard starts.
- Before the run: does luck ever get there? From the usual starts a new brain never does (0 of 400). Wall's brain flies through the widest hole in 50 of 400 drives and parks in 40, Roll's in 84 and 48, without ever having seen the
  level. From practice starts both park in more than 80%. (`make luck LEVEL=Hole`, [`through_the_hole_by_luck`](../results/luck/through_the_hole_by_luck.png).) So this should become the easiest level in the air.
- What the reward makes cheapest, from the usual start on and discounted: park 0.83, fly through and wait 0.07, fly through and crash 0.03, hover in front of the hole -0.10, ram the wall beside it -0.14, wait on the floor -0.24. So
  taking off pays at once, and trying the hole from 5% success on. In the video the cars rammed the hole and tumbled through, because touching the wall cost too little: here half a second against the edge costs more than the
  hole pays, and a hard touch ends the drive. A test guards this order.
- Can the brain see everything that decides about success? Yes: its goal is the hole until it has passed it, then the ring, and the rays see the edges.
- Hypothesis: more than half of the usual starts succeed within 3M steps. The hole then shrinks to its smallest size, and the final brain passes the gate: at least 80% of 500 held-out starts on the hardest difficulty.
- `configs/Hole.yaml`, seed 1, 19.2M steps, side by side with `Ceiling_s1`. It starts from `Roll_s1`, because the brain of Ceiling is still learning.
- Result: **passed at the first attempt, 500 of 500 hard starts** (95% interval 99.2 to 100%), medium 500, easy 498 of 500. 45 minutes. Half of the usual starts succeed after 0.7M steps, 90% after 1.1M; from 1.0M on the hole
  shrinks, and at 3.15M it has its smallest size. While it shrinks success falls to 72% for a moment. The hypothesis holds, and it was far easier than expected.
- Is it clean? Yes: not one of the 500 hard drives touches the wall at all. The cars pass the middle of the hole within 0.13 m to the side and 0.05 m in height (standard deviations), at 10.7 m/s. The two failures on the easiest
  difficulty crash into the ground beyond the wall.
- Decision: Hole is done. The levels in the air build on each other: what it had to learn on top of Roll's brain was only where to fly through.

## Slot: slip through on one side

### Slot_s1

*2026-12-23 · the slot · [graphs](../results/runs/Slot_s1/)*

- Slot is new: as Hole, but the slot is 1.8 m wide on the easiest difficulty and 1.6 m on the hardest, and the car is 1.86 m. It fits through only lying on its side. The middle of the slot is 7 m up, its height shrinks from 7 to 5 m.
  25 s for all of it; the scripted pilot solves 495 of 500 hard starts.
- Before the run: does luck ever get there? From the usual starts never (0 of 400 through the slot, for a new brain, Roll's and Hole's). From practice starts in front of the slot Hole's brain slips through in 55 of 195 drives, Roll's in
  32 of 190, a new one in 33 of 189; and Hole's and Roll's park in about half of all practice drives. (`make luck LEVEL=Slot`, [`through_the_slot_by_luck`](../results/luck/through_the_slot_by_luck.png).) So it starts from Hole's brain.
- What the reward makes cheapest, from the usual start on and discounted: park 0.91, fly through and wait 0.15, fly through and crash 0.07, hover in front of the slot -0.07, ram the wall on its side -0.13, wait on the floor -0.24.
  A test guards this order. In the video the cars rammed the slot and landed badly.
- Can the brain see everything that decides about success? Yes: its goal is the slot until it has passed it, its roof direction points to the side it should lie on, and the rays see the edges.
- Hypothesis: the way is learnt backwards again, like the roll and the ceiling: first catching itself behind the wall, then the slot, last the way up to it. The usual starts begin to succeed after 10M to 25M steps, and the final brain
  passes the gate: at least 80% of 500 held-out starts on the hardest difficulty.
- `configs/Slot.yaml`, seed 1, from `Hole_s1`, 40M steps like Ceiling, because on Ceiling the usual starts woke up only at 21M.
- **Result: passed.** 40.0M steps in 87.5 minutes, for most of it beside another training. The final brain parks from 500 of 500 held-out starts on the hardest difficulty (95% interval 99.2 to 100%), 500 of 500 on the medium and 500 of 500 on the
  easiest one, in 6.0 s on average; the scripted pilot needs 17 s.
- The usual starts succeed much earlier than expected: half of them after 2.0M steps, nine in ten after 2.6M, and the slot has its smallest size after 4.4M. Every checkpoint from 2.4M on passes the gate. The way was learnt backwards again, as the
  graph shows, only very fast. 40M steps were far more than needed; CarPark and Traffic get 19.2M, which leaves room enough.
- **How it does it, looked at before believing it:** in all 50 recorded drives the car lies on its side in the slot, at 86 to 94 degrees, for 0.8 s (median), and keeps at least 0.11 m from the edges, 0.18 m in the median. In 4 of 500 drives the body
  touches anything at all, each time for a moment while landing. It lies down 7 m before the wall and is upright again 8 m behind it. It flies through a little left of the middle, always in the same place.
- Healthy: KL of one update never above 0.06, explained variance above 0.6 in 95% of the summaries, no swap, no alert.
- Decision: Slot is done. Traffic starts from this brain.

## Car park: land in the only free bay

### CarPark_s1

*2026-12-23 · the car park · [graphs](../results/runs/CarPark_s1/)*

- CarPark is new: four full rows of parked cars from edge to edge of the platform and one free bay in the second row. The car has to fly over the first row and stop with all of it between the lines of the bay (2.9 x 5.4 m), either way round.
  On the easiest difficulty the bays on both sides are free as well, on the hardest there is 1 m to the next car on each side. 25 s; the scripted pilot solves 500 of 500 hard starts in 9.2 s on average.
- Before the run: which brain is the best to start from? With the randomness of training, 400 practice drives each: Roll's brain parks in 123, Wall's in 122, a new one in 35, Hole's in 18, Slot's in 0. From the usual starts Wall's parks in 20 of 400, Roll's
  in 1. ([`in_the_bay_by_luck`](../results/luck/in_the_bay_by_luck.png) for the new one, Hole's and Slot's.) So it starts from Wall's. Slot's brain drives backwards out of the bay, even from a perfect place in it.
- What the reward makes cheapest, from the usual start on and discounted: land in the bay 0.85, hover above it 0.08, dive into the cars beside it 0.01, wait on the floor -0.24, crash at once -0.35. A test guards this order.
- Can the brain see everything that decides about success? Yes: the bay never moves, it sees where it is from there, and its own heading.
- Hypothesis: this is easy for a brain that can jump a wall. Half of the usual starts succeed within 3M steps, the hardest difficulty is reached by 8M, and the final brain passes the gate: at least 80% of 500 held-out starts on the hardest
  difficulty. It flies straight there, without the "needless high spiral" of the video.
- `configs/CarPark.yaml`, seed 1, from `Wall_s1`, 19.2M steps. At first beside `Slot_s1`.
- **Result: passed.** 19.2M steps in 58 minutes, always beside another training. The final brain parks from 479 of 500 held-out starts on the hardest difficulty (95.8%, 95% interval 93.7 to 97.2%), from 500 of 500 on the medium and 493 of 500 on the
  easiest one, in 5.3 s on average; the scripted pilot needs 9.2 s. Half of the usual starts succeed after 1.55M steps, nine in ten after 2.5M, and the hardest difficulty is reached after 6.4M, all as expected. Every checkpoint from 2.4M on passes the gate.
- **How it does it:** it flies straight to the bay, 2.6 m high in the median and never above 3.3 m, without the high spiral of the video. In all 50 recorded flights it comes in from the left, over the corner of the car on that side, and turns into the bay on the last metres.
  In all 48 recorded flights that parked it turns round in the air, brakes with the main rocket and lands facing back. Nobody told it that the bay may be used either way round.
- **Where it fails:** all 21 failures on the hardest difficulty are the same one. From starts more than 8 m to the left (59 of 79 park) it comes in so slanted that it clips the car on the left of the bay. From everywhere else it parks from 420 of 421.
  The 7 failures on the easiest difficulty stop in the bay, but askew and not between the lines, and stay there: also starts on the far left.
- For once the way was **not** learnt backwards. Wall's brain could fly over a row already, so the whole flight from the usual start worked after 1.6M steps, on its way down from odd places above the bay only after 9.6M. The graph used to claim otherwise in its title;
  now the title follows from the data.
- Healthy: KL of one update never above 0.031, explained variance above 0.9 in 97% of the summaries, no swap, no alert.
- What it cost: this brain parks on Drive from 63 of 100 hard starts and on Wall, where it came from, from 46 of 100; the brain it started from managed 99 and 99 ([`retention_matrix`](../results/comparisons/retention_matrix.png)).
- Decision: CarPark is done. The bay is always the same one, on the course too, so this brain has learnt to land in this bay, not in any free one.

## Traffic: over the truck

### Traffic_s1

*2026-12-23 · the traffic · [graphs](../results/runs/Traffic_s1/)*

- Traffic is new: a road 9.6 m wide and 100 m long. A truck, 10 m long and 3.5 m high, drives ahead of the car at 4 m/s; on the other lane a bus comes the other way, at 6 m/s on the easiest difficulty and 10 m/s on the hardest. The car has to fly
  over the truck, within 4.5 m above its roof, and stop in a ring further down the road before the truck gets there. 15 s; the scripted pilot solves 500 of 500 hard starts in 11.1 s on average.
- Before the run: does luck ever get there? From the usual starts almost never: over the truck 1 of 400 for Slot's brain and 0 of 400 for a new one and Hole's, parked 0 of 400 for all of them. From practice starts behind the truck Slot's brain gets
  over it in 33 of 176, and it parks in 80 of 400 practice drives, Hole's in 47, a new one in 17. ([`over_the_truck_by_luck`](../results/luck/over_the_truck_by_luck.png).) So it starts from Slot's brain, the one before it.
- What the reward makes cheapest, from the usual start on and discounted: fly over the truck and park 0.83, fly over it and wait 0.07, fly over it and crash 0.00, follow it -0.14, ram it -0.23, stand still -0.77. A test guards this order. In the
  video the cars followed the truck, and a reward for height without a limit sent them into space.
- Can the brain see everything that decides about success? Yes: its goal is the gate above the truck until it has passed it, then the ring, and it sees place and speed of the nearest vehicle.
- Hypothesis: learnt backwards as always: first the way down to the ring, then the flight over the truck, last the climb behind it. The usual starts begin to succeed after 3M to 10M steps, and the final brain passes the gate: at least 80% of 500
  held-out starts on the hardest difficulty.
- `configs/Traffic.yaml`, seed 1, from `Slot_s1`, 19.2M steps. At first beside `CarPark_s1`.
- **Result: passed.** 19.2M steps in 62 minutes, beside another training. The final brain parks from 500 of 500 held-out starts on the hardest difficulty (100%, 95% interval 99.2 to 100%), and from 500 of 500 on the medium and on the easiest one. It
  needs 6.7 s on the hardest, the scripted pilot 11.1 s. Half of the usual starts succeed after 2.65M steps, nine in ten after 3.55M, the hardest difficulty is reached after 5.85M: a little faster than expected.
- **How it does it:** one low arc. In the 50 recorded hard drives the middle of the car passes 1.0 to 2.7 m above the truck's roof at 18 to 21 m/s, the wheels come down 18 to 26 m in front of it, and there are at least 1.3 m to the bus at the side
  (0.9 m on the easiest difficulty). In none of the 1,500 final drives did the body touch anything. Nobody follows the truck, nobody flies into space.
- Learnt roughly backwards: coming down in front of the truck after 0.8M steps, over it after 3.2M, climbing behind it after 3.2M. The usual start came with the climb.
- **It forgot the easy bus for a while.** From 5.85M steps on it only met the fastest bus. Between 7M and 11.2M the brains still parked from every hard start, but on the easiest difficulty from 6 to 37 of 100: on the way down they drifted towards the
  other lane, where the fast bus has already gone by, and clipped the slow one, which is just there. From 12.8M on the path stayed in its lane and all difficulties worked again. A slow bus is not an easier fast bus but another situation, and what is not
  practised gets lost, even within one level.
- Health: the first updates changed the brain a lot (KL up to 0.24, below 0.05 after 0.5M steps), because Slot's brain had never seen traffic. Explained variance above 0.9 in 84% of the summaries, no swap. The alert "reward without success" came while all
  cars rammed the truck, and was over once they climbed.
- What it cost: on Slot, where it came from, this brain passes from 40 of 100 hard starts, and the brain it started from from 100. On Drive it still parks from 95 of 100 ([`retention_matrix`](../results/comparisons/retention_matrix.png)).
- Decision: Traffic is done, and with it the last level of the plan. For the course: when one brain learns everything, some of its drives should stay on the lower difficulties.

## Loop: all the way round

### Loop_s1

*2026-12-23 · the ramp and the loop, an extra level for the course · [graphs](../results/runs/Loop_s1/)*

- Loop is new. The plan's course has a ramp and a loop, but none of its levels teaches them. The car takes a ramp 7 m long, drives round a loop 15 m high that winds sideways like a corkscrew, and stops in a ring. The ramp rises at 5 degrees on
  the easiest difficulty and at 12 on the hardest. 30 s; the scripted pilot solves 500 of 500 hard starts in 13.7 s on average.
- Before the pilot could do that, the physics had to be put right. The physics engine looks for contacts ahead of a fast car, and on a curved track it found some where there were none: at every speed from 8 to 14 m/s the nose struck smooth
  track like a wall. Now the wheels drive on the surface, and the body can only hit a core 25 cm behind it. A test drives 60 cars round at 8, 11 and 14 m/s: all of them get round, and not one body touches anything.
- Where is the gap in the rule? With checks at every quarter of the way round a car could fly from one to the next and touch the track briefly at each, as the first brain of Ceiling did with the ceiling. So there is a check at every eighth, with less
  than 2 m between them where nobody looks, and each needs three wheels on the track and the roof within 25 degrees of where it belongs.
- Before the run: does luck ever get there? Over the top of the loop from the usual starts never (0 of 400 for a new brain, Drive's, Ceiling's and Slot's). From practice starts in front of the top a new brain does in 39 of 152 drives, Drive's in 31 of 167, Ceiling's in
  26 of 173, Slot's in 24 of 173. (`make luck LEVEL=Loop`, [`round_the_loop_by_luck`](../results/luck/round_the_loop_by_luck.png).) So practice is needed, and it is enough. It starts from Drive's brain, which knows how to drive and has no habit of taking off.
- What the reward makes cheapest, from the usual start on and discounted: go on to the end 0.59, stop -0.20, crash on the way to the next goal -0.25. It stays like that at every check round the loop; a test guards the order. Going on pays once 6% of the tries
  succeed. All eight places to touch share the pay of 0.3 for touching them.
- Can the brain see everything that decides about success? Yes: its goal is always the next check, and it sees where the roof belongs there.
- Hypothesis: learnt backwards again: first stopping behind the loop, then the way down, last the climb with a run-up. The usual starts begin to succeed after 3M to 10M steps, and the final brain passes the gate: at least 80% of 500 held-out starts on the
  hardest difficulty. It keeps its wheels on the track all the way round.
- `configs/Loop.yaml`, seed 1, from `Drive_s1`, 19.2M steps. At first beside `Traffic_s1`.
- **Result: passed.** 19.2M steps in 47 minutes, half of the time alone. The final brain parks from 500 of 500 held-out starts on the hardest difficulty (100%, 95% interval 99.2 to 100%), and from 500 of 500 on the medium and on the easiest one. It
  needs 8.1 s, the scripted pilot 13.7 s.
- **It really drives round.** In all 50 recorded hard drives all four wheels are on the track all the way between the first and the last eighth of the loop, at 22 m/s over the top, main rocket on. The hole in the rule that I had been afraid of, flying
  from check to check, was not used. In none of the 500 hard drives did the body touch anything; it did in one of the easy ones.
- **Learnt backwards, quarter by quarter:** Drive's brain could already stop behind the loop. The last quarter worked after 2.4M steps, the third after 3.2M, the second after 4.8M, the first after 5.6M. All that time not one car from the usual start arrived. On
  the easiest difficulty all 100 waited at the ramp until 3.2M steps, after 4.8M 90 of them took it and got no further than the loop, and after 6.4M all 100 parked. The hardest difficulty was reached after 9.45M steps, and every checkpoint from 8.0M on passes the gate.
- The alert "reward without success" came after five minutes: the reward rose from -10 to -0.5 because the cars stopped scraping along the ramp. It was right that nothing had been learnt yet, and it would have been wrong to stop the run for it.
- Healthy: KL never above 0.043, explained variance above 0.9 in 96% of the summaries, no swap.
- What it cost: on Drive, where it came from, this brain parks from 63 of 100 hard starts, and the brain it started from from 100 ([`retention_matrix`](../results/comparisons/retention_matrix.png)).
- Decision: Loop is done. A brain that has no success at all for 5.6M steps need not be stuck: the practice starts showed all the time that it was learning.

## Zigzag: between the pillars

### Zigzag_s1

*2026-12-23 · the zigzag, an extra level for the course · [graphs](../results/runs/Zigzag_s1/)*

- Zigzag is new, one of the obstacles that the owner asked for on top of the plan's. Four rows of pillars 6 m high from edge to edge of the platform, every other row shifted by half a gap, then a ring. The gaps shrink from 6 m to 3.4 m; the car is
  1.86 m wide. A row counts as passed only below the tops of its pillars. 30 s; the scripted pilot solves 498 of 500 hard starts in 11.3 s on average.
- Before the run: does luck ever get there? Drive's brain gets past the first row in 311 of 400 usual starts and parks in 20, a new one in 219 and 0, Slot's in 226 and 1. From practice starts Drive's parks in 175 of 400. (`make luck LEVEL=Zigzag`,
  [`through_the_pillars_by_luck`](../results/luck/through_the_pillars_by_luck.png).) So it starts from Drive's brain.
- What the reward makes cheapest, from the usual start on and discounted: go on to the end 0.66, stop -0.20, crash into the next row -0.26. The same between the rows; a test guards the order. At first a crash cost 0.3, and then it was only 0.02 worse
  than stopping: too close, so it costs 0.35 as on Slot, CarPark and Traffic.
- Can the brain see everything that decides about success? Yes: its goal is the next row, and its rays see the pillars.
- Hypothesis: the easiest new level so far. Half of the usual starts succeed within 1M steps, the hardest difficulty is reached by 5M, and the final brain passes the gate: at least 80% of 500 held-out starts on the hardest difficulty. It drives, it does not fly.
- `configs/Zigzag.yaml`, seed 1, from `Drive_s1`, 19.2M steps.
- Run on 2026-12-24, 37 minutes for 19.2M steps.
- Result: **pass.** 486 of 500 held-out starts on the hardest difficulty, 97.2% (95% interval 95.4 to 98.3%), in 7.6 s on average; the scripted pilot needs 11.3 s. It drives all the way at 8 m/s and never leaves the ground.
  It parks 11 cm from the middle of the ring. 12 of the 14 failures hit the first row, after a start that was turned far away from every gap.
- The hypothesis was too hopeful about the speed: half of the usual starts succeeded after 1.3M steps, not 1M, and the hardest difficulty was reached after 7.7M, not 5M. Every step of the difficulty moves the pillars, and each time the car had
  to find its lines again.
- Surprise: on the easiest difficulty, with gaps of 6 m, the same brain solves only 323 of 500 (64.6%, 60.3 to 68.7%), and on the medium one 448 of 500. Most of those crashes are in the third and fourth row. At 3M steps it still managed 90% there.
  So it does not steer by what its rays show alone: it has learnt by heart where the pillars stand on the hardest difficulty, which was the only one it met for the last 11M steps. For the gate that does not matter. For the course it does, where the
  gaps are 3.8 m wide.
- One alert, "Unity gone", two seconds before the end: a false alarm, because the run was just closing. The launcher now looks a second time before it says so.
- Decision: the gate is passed. The brain for the course has to be taught on all difficulties, not only on the hardest.

## One brain for all levels

### Taught_s1

*2026-12-24 · one brain for all the levels, taught by ten · [graphs](../results/runs/Taught_s1/)*

- Every new level wiped out most of what a brain could do before ([`retention_matrix`](../results/comparisons/retention_matrix.png)): Traffic's brain solves nothing but Traffic and a little of Drive. The course needs all of it in one brain. PPO on all levels at once would be the plain way, but it would have to find
  out everything a second time. So the ten brains that passed the levels teach one: it drives on all levels, and in every situation it gets into, the brain that passed that level says what it would do there. This is DAgger with several teachers
  (`python/rocketcar/teach.py`). No scripted pilot teaches anything: the teachers have learnt everything by trial and error.
- Then its critic, the part of PPO that judges how good a situation is, learns from what really followed on all levels and on the course, with a gamma of 0.998 instead of 0.995: a drive over the course takes most of a minute, and with 0.995 what comes
  8 s later counts half.
- Tried in miniature first, with two teachers and 180 steps of learning at the end: 99 of 100 on Drive, 81 of 100 on Zigzag.
- Hypothesis: with 10 rounds of 0.6M situations and 1500 steps of learning each, the pupil reaches at least 80% of 100 held-out hard starts on every one of the ten levels, with a network of the usual size (3 layers of 256). If some level stays
  below that while the others are fine, the network is too small.
- `python -m rocketcar.teach Taught_s1 --teachers Drive=Drive_s1 Zigzag=Zigzag_s1 Wall=Wall_s1 Roll=Roll_s1 Loop=Loop_s1 Ceiling=Ceiling_s1 Hole=Hole_s1 Slot=Slot_s1 CarPark=CarPark_s1 Traffic=Traffic_s1 --rounds 10`
- Result: **the hypothesis holds, and the smallest network was enough.** After 25 minutes and 6.0M situations the one brain solves, of 100 held-out hard starts each: Drive 100, Zigzag 93, Wall 100, Roll 100, Loop 100, Ceiling 100, Hole 99, Slot 100, CarPark 96, Traffic 100. Four rounds
  would have done: after 8 minutes it was at 97 or more everywhere. Its critic explains 86 to 99% of the differences between situations on every level, and 97% on the course.
- Surprise: how easy it was. Ten brains that had each forgotten the levels of the others fit into one of the same size.
- Decision: this is the brain that starts on the course.

## Course: everything in one drive

### Before the first run on the course

*2026-12-24*

- Does luck ever get there? `make luck LEVEL=Course` lets the taught brain and a new one drive on the course, as randomly as in training, from moments of the pilot's recorded drives. Share of the drives that get past the obstacle they start before, taught (new): zigzag
  23 of 64 (19), ramp 14 of 77 (29), loop 76 of 78 (23), wall 12 of 77 (4), ceiling 29 of 93 (9), hole 32 of 58 (1), slot 37 of 73 (12), parking 1 of 80 (1). So every obstacle is passed now and then, and only parking is rare. From the start line 13 of 200 get past the
  zigzag and 1 past the loop. ([`on_the_course_before_training`](../results/luck/on_the_course_before_training.png).)
- Why it cannot park there although it can on CarPark: with the same view of the bay itself it stops about 2.5 m beside it and then stands still. On the course there is a wall behind the bay and the edges are elsewhere, and the brain never had a reason not to rely on them.
- What the reward makes cheapest, discounted and from any obstacle on: going on to the end 0.41 to 0.91, waiting -0.10, crashing at the next obstacle about -0.15. Going on pays as soon as 5 to 8% of the tries succeed. Every obstacle is worth the same, and progress is signed, so there is
  nothing to be earned by going back and forth. A test guards this (`OnTheCourseItAlwaysPaysToTryTheNextObstacle`).
- Can the brain see everything that decides about success? Its goal is always the next obstacle's, and its place is measured from that obstacle, as on the level that teaches it. A test compares the two. Nothing on the course needs a full roll.
- A car that stands still uses up 1500 steps, one that crashes about 40. Behind the slot, 94% of all steps came from cars that stood still. So training cuts off an episode in which nothing has got better for 10 s. The trainer counts that as time run out, not as an end, so it changes
  no incentive. Tests never do it.

### trial_d, trial_e, trial_f

*2026-12-24 · how fast may the taught brain change?*

- Three trials of 3 to 4.5 minutes on the course with the small levels beside it. Like all trials they are not among the results.
- With the settings of the small levels (learning rate 3e-4, batches of 2048) one update moved the policy three to six times as far as in earlier runs (KL 0.095). After 1.4M steps Traffic had fallen from 100 to 7% and Slot to 37%, and on the course the slot from about 50 to 25%.
- With a learning rate of 1e-4 the KL is 0.028, Traffic keeps 99% and Slot 89%, and 10% of the drives from the start line get past the loop, instead of 2.5%. With batches of 8192 instead it is nearly the same: 0.034, 97%, 91% and 8.5%.
- Decision: a learning rate of 1e-4 for the course. All else stays as on the small levels, except for gamma.

### Course_s1

*2026-12-24 · the full course · [graphs](../results/runs/Course_s1/)*

- The whole of the project in one run: seven obstacles in a row in one drive, with the layout that the owner approved. 60% of the cars are on the course, 4% on each of the ten small levels, so that nothing gets lost. Of the drives on the course 30% begin at the start line, the others at
  a moment of a recorded drive, at every obstacle equally often.
- Hypothesis: the first car parks from the start line before 20M steps. The final brain passes the gate: at least 80% of 500 held-out starts. It still solves at least 80% on every small level. If it stalls, then at the car park or at the wall, where luck helps least.
- Pass mark, set before the run: 80% of 500 held-out starts from the start line, without randomness. The course has only one difficulty.
- `configs/Course.yaml`, seed 1, from `Taught_s1`, 90M steps, at most 180 minutes.
- While it ran, after 28M steps: 90% of the drives from the start line got round the loop, and none over the wall behind it. In 99 of 100 drives the car stopped at the same place behind the loop, give or take 30 cm, and waited there for the end. From moments of the pilot's drives
  nearer to the wall it did get over it: with the wheels still on the ground in 0 of 83 tries after 9M steps and in 19 of 83 after 27M, and out of the air nearly always.
- Why it waited: the critic thought standing there worth -0.01 and driving on towards the wall -0.03 to -0.08. That was even right. Waiting costs very little on the course: 0.3 for 90 s, so 0.1 for ever, half of what a crash costs. On the small levels waiting for ever costs 0.20 to 0.30, about as much as a
  crash. My reckoning before the run had said that going on pays once 5 to 8% of the tries succeed, but it took for granted that whoever gets over the wall gets to the end. As long as nobody could park, there was nothing to be had behind the wall but the next obstacle to crash into.
- I was about to stop the run and make crashes cheaper. Then, after 30M steps, the cars learnt to park from right in front of the car park, and within one million steps that went back through the whole chain: from 0 to 78% over the wall and to 26% parked, from the start line and with the noise of training.
  ([`obstacles_in_training`](../results/runs/Course_s1/obstacles_in_training.png), [`worth_of_the_way`](../results/runs/Course_s1/worth_of_the_way.png).)
- 90.0M steps in 153 minutes, with tests and graphs beside it in the first half. No alert, no swap; KL never above 0.054.
- **Result: passed, at the first attempt.** The final brain parks from 493 of 500 held-out starts (98.6%, 95% interval 97.1 to 99.3%), in 27.9 s; the scripted pilot needs 67. All 7 failures are crashes into a pillar of the zigzag within 3 s of the start.
- A closer look at 5,000 other held-out starts, which no gate uses (`--only more`): 4,931 parked (98.6%, 98.3 to 98.9%). All 69 failures are in the zigzag, 62 of them at its first row. Whoever got through the zigzag also parked, 4,931 of 4,931. Half of the failures begin in the
  left quarter of the start area with the nose to the left: 34 of 619 such starts fail, and 35 of 4,381 others.
- Why there: seen from above ([`between_the_pillars`](../results/runs/Course_s1/between_the_pillars.png), 1,500 of these drives with every path recorded, `--only zigzag`), the drives part in front of every pillar, and the cars that hit it start in between those that pass it on the left and those that pass it on the right. The brain's commands change smoothly with
  what it sees, so between left and right there is always a strip that leads straight to the pillar. More training can make it narrower, not more.
- **It takes every obstacle as it was meant to.** In all 49 recorded drives that parked: four wheels on the loop all the way, 21 m/s at its top; over the wall at a height of 6 m, straight out of the loop; one unbroken stretch of at least 2.16 s on the ceiling, 21 m long; through the hole 0.4 m off its middle; through the slot
  lying at 92 degrees; and all of them swing round in the air and land in the bay backwards, 6 cm from its middle.
- **It still knows the small levels.** On the hardest difficulty, 500 each: Drive 498, Zigzag 460, Wall 495, Roll 493, Loop 500, Ceiling 500, Hole 500, Slot 500, CarPark 468, Traffic 500. So one brain passes all eleven gates.
- The hypothesis: the gate and the small levels right; the first car from the start line much too early (31M steps instead of 20M); where it would stall right, it was both the wall and the car park.
- Every saved brain from 33.0M steps on passes the gate but one. **The brain of 69.0M steps managed only 53 of 100**: it got to the car park in all 100 drives, and in 47 it then stood still 0.3 to 0.6 m beside the middle of the bay, with a side of the car over the line. Training showed 92% at that time, because there the noise
  nudges the car in. The next brains were back at 91 and 98. The same trap as in the first good Drive brain: only the test without noise shows it.
- What got lost: the easier difficulties of CarPark. The taught brain parked from 491 of 500 on the easiest one, this one from 396. All small levels were at their hardest difficulty from the first step to the last, and what is not practised goes, as on Traffic. Zigzag was weak on its easiest difficulty before (303 of 500, now 343).
  (The taught brain was tested on all levels and difficulties for this: `make eval RUN=Taught_s1 ARGS='--only final'`.)
- Entropy per action rose from 1.35 to 1.73 and levelled off after 75M steps, instead of falling slowly. The taught brain began with little noise, and most moments of a drive forgive more. The test runs without noise.
- Decision: the course is done, and this brain goes into the app. If anyone goes on, a second seed comes first, because this is one run. In it a part of the practice on the small levels should stay on the easier difficulties, so that they are not lost.

## Afterwards: do the instructions work?

### Drive_s1 once more, in a fresh copy

*2026-12-26 · a trial of the README, without a page of its own*

- What: can someone who has only this repository train a brain with it? It was copied afresh, without any brain, app or saved data, and the commands of the README were run in it as they stand there, from `make build` to the app with the new brain.
  The Python environment and ML-Agents were there already, so `make setup` was not part of the trial.
- Expected, as the README promises: ten minutes, and about 100% on every difficulty.
- Result: **yes.** 6.4M steps in 10.3 minutes, alone. The final brain parks from 500 of 500 held-out starts on each of the three difficulties (95% interval 99.2 to 100%), and every checkpoint since 2.8M steps is above the gate.
  It has the seed of the first `Drive_s1`, but its numbers on the way are not the same, because the timing of four apps and a trainer never is.
