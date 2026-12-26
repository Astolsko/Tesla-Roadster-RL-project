# Report: a rocket car that learnt to drive and fly

A car with five rockets, a physics simulation in Unity, and a brain that learns by trial and error (PPO, with Unity ML-Agents). Everything runs on one Mac mini. The car learnt one obstacle at a time, and
at the end sixty cars at once take on [one full course](course.md) with seven of them in a row. **It gets to the end of that in 493 of 500 (98.6%, 97.1 to 99.3%) drives**, from starts it had never seen, in 27.9 seconds each.

![One drive over the whole course](../results/runs/Course_s1/sequence.png)

[How it learnt that](levels/course.md), and [the film](../results/runs/Course_s1/learning.mp4) of it (a download).

- [The result on every level](#the-result-on-every-level)
- [One brain for everything](#one-brain-for-everything)
- [How the work went](#how-the-work-went)
- [What went wrong, and what it taught us](#what-went-wrong-and-what-it-taught-us)
- [What is still open](#what-is-still-open)

## The result on every level

A level counts as passed when its brain succeeds in 80% of 500 starts it has never seen, on the hardest difficulty; Drive, on which all others build, needs 90%. In brackets: the 95% Wilson interval.

| Level | Task | On the hardest difficulty | |
|---|---|---|---|
| [Drive](levels/drive.md) | stop inside a ring | 500 of 500 (100.0%, 99.2 to 100.0%)<br>500 of 500 (100.0%, 99.2 to 100.0%)<br>498 of 500 (99.6%, 98.6 to 99.9%) | passed at the fifth attempt, then with three seeds |
| [Zigzag](levels/zigzag.md) | drive through four rows of pillars with gaps of 3.4 m | 486 of 500 (97.2%, 95.4 to 98.3%) | passed at the first attempt |
| [Ramp and loop](levels/loop.md) | drive all the way round a loop 15 m high | 500 of 500 (100.0%, 99.2 to 100.0%) | passed at the first attempt |
| [Wall jump](levels/wall.md) | fly over a wall of up to 4 m and stop behind it | 497 of 500 (99.4%, 98.3 to 99.8%) | passed at the first attempt |
| [Barrel roll](levels/roll.md) | the same, with a full roll in the air | 500 of 500 (100.0%, 99.2 to 100.0%) | passed at the fifth attempt |
| [Ceiling](levels/ceiling.md) | stick to a ceiling 12 m up, upside down, and land again | 500 of 500 (100.0%, 99.2 to 100.0%) | passed at the first attempt |
| [Hole](levels/hole.md) | fly through a hole of 3.4 x 2.4 m in a wall | 500 of 500 (100.0%, 99.2 to 100.0%) | passed at the first attempt |
| [Slot](levels/slot.md) | slip on its side through a slot 1.6 m wide; the car is 1.86 m | 500 of 500 (100.0%, 99.2 to 100.0%) | passed at the first attempt |
| [Car park](levels/car-park.md) | fly over parked cars and land in the only free bay, 1 m from the next car on both sides | 479 of 500 (95.8%, 93.7 to 97.2%) | passed at the first attempt |
| [Traffic](levels/traffic.md) | fly over a moving truck, keep clear of a bus, and stop on the road ahead | 500 of 500 (100.0%, 99.2 to 100.0%) | passed at the first attempt |
| [**Full course**](levels/course.md) | everything but the barrel roll and the traffic, in one drive | 493 of 500 (98.6%, 97.1 to 99.3%) | passed at the first attempt |

![Success and training time of all levels](../results/comparisons/level_comparison.png)

How they got there. Between the last brain that managed 10% or less and the first that passed lie only 0.8 to 4.0 million steps, on every level:

![Held-out success on every level during training](../results/comparisons/learning_curves.png)

One drive in one picture, on four of the levels:

![Round the loop](../results/runs/Loop_s1/sequence.png)

![To the ceiling and back](../results/runs/Ceiling_s1/sequence.png)

![On its side through the slot](../results/runs/Slot_s1/sequence.png)

![Backwards into the only free bay](../results/runs/CarPark_s1/sequence.png)

## One brain for everything

What can each brain do on all the levels? Every new level wiped out most of what a brain could do before, until one brain was taught by the ten that had passed the levels, and went on practising all of them while it trained on the course:

![What each brain can still do](../results/comparisons/retention_matrix.png)

The brain of the full course passes every one of the eleven tests, which ask for the hardest difficulty. Beside the ten brains that were trained for one level each it is clearly worse only on the zigzag (Fisher's exact test, p = 0.0004). On the barrel roll it is a borderline case (p = 0.015, where ten comparisons call for 0.005), and the other differences may well be chance:

![The one brain beside the ten that were trained on one level each](../results/comparisons/one_brain_for_all.png)

On the easier versions of two levels it is weaker: in the car park it has lost some of what it could do there, because it no longer met them in training, and the easy zigzag had been a weakness of its teacher already. 500 starts for each number:

| Level | On the hardest difficulty | Medium | Easy |
|---|---|---|---|
| Drive | 498 of 500 (99.6%, 98.6 to 99.9%) | 498 of 500 (99.6%, 98.6 to 99.9%) | 500 of 500 (100.0%, 99.2 to 100.0%) |
| Zigzag | 460 of 500 (92.0%, 89.3 to 94.1%) | 418 of 500 (83.6%, 80.1 to 86.6%) | 343 of 500 (68.6%, 64.4 to 72.5%) |
| Wall jump | 495 of 500 (99.0%, 97.7 to 99.6%) | 497 of 500 (99.4%, 98.3 to 99.8%) | 498 of 500 (99.6%, 98.6 to 99.9%) |
| Barrel roll | 493 of 500 (98.6%, 97.1 to 99.3%) | 499 of 500 (99.8%, 98.9 to 100.0%) | 499 of 500 (99.8%, 98.9 to 100.0%) |
| Ramp and loop | 500 of 500 (100.0%, 99.2 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) |
| Ceiling | 500 of 500 (100.0%, 99.2 to 100.0%) | 499 of 500 (99.8%, 98.9 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) |
| Hole | 500 of 500 (100.0%, 99.2 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) |
| Slot | 500 of 500 (100.0%, 99.2 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) | 495 of 500 (99.0%, 97.7 to 99.6%) |
| Car park | 468 of 500 (93.6%, 91.1 to 95.4%) | 421 of 500 (84.2%, 80.7 to 87.1%) | 396 of 500 (79.2%, 75.4 to 82.5%) |
| Traffic | 500 of 500 (100.0%, 99.2 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) | 500 of 500 (100.0%, 99.2 to 100.0%) |

## How the work went

| | What | Result |
|---|---|---|
| 1 | Tools installed; Unity's own 3DBall example trains | [it does](../results/installation-check/) |
| 2 | The car, driven by hand and by script | scripted pilots hover, jump a wall, roll and stick to a ceiling in 80 of 80 (100.0%, 95.4 to 100.0%) flights ([graph and film](../results/manoeuvres/)) |
| 3 | Training, monitoring, testing, graphs | about 10,800 steps a second with 200 cars ([benchmark](../results/benchmark/)) |
| 4 | Drive with three seeds, and experiments with its reward | [all three seeds pass](levels/drive.md) |
| 5 | Wall jump and barrel roll, and what a brain from the level before is worth | [wall jump](levels/wall.md), [barrel roll](levels/roll.md) |
| 6 | Ceiling, hole and slot | [ceiling](levels/ceiling.md), [hole](levels/hole.md), [slot](levels/slot.md) |
| 7 | Car park and traffic, and the two levels that the course needed: ramp and loop, zigzag | [car park](levels/car-park.md), [traffic](levels/traffic.md), [ramp and loop](levels/loop.md), [zigzag](levels/zigzag.md) |
| 8 | One brain for all levels, then the full course | [full course](levels/course.md) |

## What went wrong, and what it taught us

- **A crash was cheaper than waiting.** The first car learnt to dive at its goal. Since then every reward file was checked for what it makes cheapest before a run started.
- **Luck could not find success.** "No opinion" fired every rocket at half power, so an untrained car never once stood still: 0 of 400 (0.0%, 0.0 to 1.0%) tries. Since 0 means "off", it is
  93 of 400 (23.2%, 19.4 to 27.6%). Four trainings had failed on this, and no reward could have saved them. `make luck` now measures it first.
- **Noise hid a mistake.** Training acts with some randomness, the test without. The first good brain parked in 500 of 500 (100.0%, 99.2 to 100.0%) hard starts with the noise, but in
  453 of 500 (90.6%, 87.7 to 92.9%) without it. `make eval RUN=<id> ARGS='--only noise'` shows the difference. It happened again on the course: the brain of 69.0M steps parked in only 53 of 100 test drives, while training looked as good as ever.
- **A reward that can be cheated need not be, but at a higher weight it was.** Paid for approaching and not charged for driving away, the car first learnt to park and then gave it up for shuttling
  back and forth over the goal: 0 of 500 (0.0%, 0.0 to 0.8%), with a reward of 10.2 where parking earns 2.8.
- **What the car cannot see it cannot learn.** On the barrel roll nothing told the car whether it had already rolled, because a full turn ends as it began. Four trainings failed, and a cheaper crash did not help. The fifth, with that one
  thing made visible, passed with 500 of 500 (100.0%, 99.2 to 100.0%).
- **A perfect score can mean that the check is too easy.** The first brain for the ceiling passed 500 of 500 hard starts by tapping it for a quarter of a second. The task is to stick to it. The check now asks for a full second, and only
  looking at how the cars passed showed that this was needed.
- **Every new level wipes out the tricks of the ones before.** After the ceiling or the hole a brain that could do the barrel roll in 100 of 100 (100.0%, 96.3 to 100.0%) drives manages 0 of 100 (0.0%, 0.0 to 3.7%). Driving to a goal on flat ground survives best, but not everywhere: on Drive the brain of the slot still parks from
  100 of 100 (100.0%, 96.3 to 100.0%) of the hardest starts, those of the car park and of the loop only from 63 of 100 (63.0%, 53.2 to 71.8%) and 63 of 100 (63.0%, 53.2 to 71.8%).
- **Ten brains fit into one of the same size.** The course needs all the tricks at once, so the ten brains that had passed the levels taught a new one: it drove, and they told it what they would do in its place. After 25 minutes it could do everything they can. No scripted pilot taught it anything.
- **Waiting can be the best a car can do.** On the course every car stopped behind the loop for half an hour of training, always at the same place. The critic was right to like it there: behind the wall there was only the next obstacle to crash into, and waiting costs less than a crash. Once the cars had learnt to park, there was something to
  be had at the end, and within a million steps they came all the way from the start line. Before a run it pays to work out what trying is worth while nothing behind it works yet.
- **A brain that can fly learns new flights fast.** Until nine in ten of the usual starts succeeded, the wall took 6.05M steps, the wall with a roll 14.35M and the ceiling
  22.60M. The hole then took only 1.10M, the slot 2.55M, the car park 2.50M and the traffic
  3.55M.
- **What is not practised gets lost, even within one level.** In the traffic the difficulty rose until the bus was always fast. The brain then forgot the slow one, down to 6 of 100 easy drives, while it still managed
  100 of 100 hard ones. It found its way back by itself, but only the test on all difficulties showed that anything had been wrong.

![What a rocket should do when the brain has no opinion](../results/comparisons/ablation_controls.png)

![What two critics say about the same cars](../results/comparisons/ablation_roll_seen.png)

## What is still open

- **Only Drive was trained with several seeds.** All other levels and the course passed with one each. That others pass as well has not been tested.
- **On the course the car still fails now and then, always in the zigzag.** [Why that is, and why more training will hardly end it](levels/course.md#where-it-still-fails).
- **It knows these obstacles, not obstacles in general.** The free bay is always the same one, the course has one layout, and on the zigzag the brain knows by heart where the pillars stand.
- **Easy versions get lost.** Some brains are worse on easier settings than on the hardest one, because in the end they only met the hardest. The pages of the [levels](levels/README.md) say where.
