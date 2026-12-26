# Full course

This is what the whole project was for: zigzag, ramp and loop, wall, ceiling, hole, slot and car park in one drive. A car has 90 seconds for all of it, and the goals count only in this order, so flying straight to the end is worth nothing. [Map and rules of the course](../course.md)

![Sixty cars on the full course, 2.5 times as fast as they were](../media/course.webp)

**Passed at the first attempt.** The brain parked from 493 of 500 (98.6%, 97.1 to 99.3%) starts that training had never used. It needs 80%. In brackets: the 95% Wilson interval. A drive takes 27.9 s; the scripted pilot needs 67.

![One drive over the whole course](../../results/runs/Course_s1/sequence.png)

**[The film](../../results/runs/Course_s1/learning.mp4)** (a download) shows sixty cars at a time with brains from the first to the last, 2.5 times as fast as it was. A scoreboard counts how many have passed each obstacle. At the end one car up close, at real speed. The brain of 120 minutes does worse than the one before it: that is a real relapse, [explained below](#where-it-still-fails).

![Fifty drives over the course](../../results/runs/Course_s1/trajectories.png)

## It takes every obstacle the way it should

Fifty of the test drives were recorded in detail. This is how the 49 of them that parked did it; medians, unless it says otherwise:

| Obstacle | |
|---|---|
| Loop | all four wheels on the track for 100% of the way round, in every drive, and 21 m/s at the top |
| Wall | the middle of the car crosses it 6.1 m up; the wall is 3.5 m high |
| Ceiling | hangs from it for 2.16 s without a break, at the very least, and drives 21 m upside down. The rule asks for one second |
| Hole | 0.4 m from its middle, at 9 m/s |
| Slot | lying on its side (92 degrees), at 13 m/s |
| Car park | 49 land backwards: the car swings round in the air and brakes with its main rocket, as on [the level that taught it](car-park.md) |

## One brain for everything

Every level before had wiped out most of what a brain could do. So before the course one brain was taught by the ten brains that had passed the small levels: it drove, and in every situation the brain that had passed that level said what it would do there. That took 25 minutes.

![What one brain has learnt from the brains of all the levels](../../results/runs/Taught_s1/teaching.png)

No scripted pilot taught it anything. All ten teachers had learnt by trial and error.

It had never seen the course, and it showed: from the start line 13 of 200 got past the zigzag, and 0 of 200 over the wall. While it trained on the course, 40% of the cars went on practising the small levels, so that nothing got lost. This is what the same brain does there now:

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

So it passes every level, and the course as well. One thing did get lost: on the easiest setting of the car park the taught brain still parked from 491 of 500 (98.2%, 96.6 to 99.1%), and now only from 396 of 500 (79.2%, 75.4 to 82.5%). All the small levels stayed on their hardest setting while it trained on the course, and what is not practised goes.
The zigzag was weak on its easier settings before: 303 of 500 (60.6%, 56.3 to 64.8%) on the easiest.

## Nothing for thirty million steps, then everything at once

After twenty minutes most cars got through the zigzag and round the loop. Then they stopped behind the loop and waited there until their time was up, always at the same place. That went on for half an hour of training, and but for a few minutes no car got over the wall.

![The obstacles in training](../../results/runs/Course_s1/obstacles_in_training.png)

Orange shows that they were learning all that time: the cars that started right before an obstacle got better at each of them. Only it did not pay yet. The critic, the part of the brain that judges how good a situation is, still expected -0.03 in front of the wall after 27M steps:
behind it there was only the next obstacle to crash into, and waiting costs less than a crash. Then the cars learnt to park, and suddenly there was something to be had at the end of the way. Within a million steps the news had travelled back through all seven obstacles to the start line.

![What the critic expects from each part of the way](../../results/runs/Course_s1/worth_of_the_way.png)

## Where it still fails

![Where the drives end](../../results/runs/Course_s1/where_it_ends.png)

Only in the zigzag: of the 7 test drives that failed, 7 hit a pillar there, within three seconds of the start. 500 drives are few for a question like this, so the same brain got more starts it had never seen,
which count for no result: 4,931 of 5,000 (98.62%, 98.26 to 98.91%) parked. All the others ended in the zigzag, 62 of 69 at its first row. **Whoever got through the zigzag got to the end:** 4,931 cars got through it, and 4,931 parked.

![Drives through the zigzag, and those that hit a pillar](../../results/runs/Course_s1/between_the_pillars.png)

From above one can see how it comes about. In front of every pillar the drives part, some pass it on the left and some on the right, and the cars that hit it come from in between. A brain like this answers similar situations with similar commands. So where left turns into right there is a narrow strip of starts
from which the car heads straight for the pillar. Training has made these strips narrow. As long as both ways are in use they will hardly vanish altogether.

Half of the crashes begin in the corner where the cars choose between the first gap and the free space beside the outermost pillar:

| The car starts | Drives | Failed |
|---|---|---|
| in the left quarter of the start area, nose to the left | 619 | 34 (5.5%) |
| any other way | 4,381 | 35 (0.8%) |

**One brain on the way was much worse, and training did not show it.** From 33.0M steps on every saved brain passed, but the one of 69.0M parked in only 53 of 100 drives. It got to the car park every time. Then it stopped up to 60 cm beside the middle of the bay, with a side over the line, and stood there until its time was up. In training
the cars act with some randomness, and that nudged them in. The brains before and after it managed 100 of 100 and 91 of 100.

## How it was trained

The same network as on every level (3 layers of 256), the same 89 inputs and 8 outputs. The run lasted 90.0M steps, 153 minutes. 70% of the training drives over the course begin further on, at a moment of a drive of the scripted pilot, nudged to the side, turned, faster or slower. Only where they begin
comes from the pilot. Tests always begin at the start line.

Two settings differ from the small levels. Later rewards count more (gamma 0.998 instead of 0.995), because a drive takes most of a minute. And the brain changes in smaller steps (a learning rate of 1e-4 instead of 3e-4), because with the usual ones it forgot the traffic and half of the slots within minutes.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second between the lines of the free bay |
| centre | up to +0.3 | together with success: all of it in the middle of the bay |
| progress | +0.4 for the whole way | an equal share for each obstacle |
| checkpoint | +0.4 for all of them | for getting past an obstacle |
| align | +0.1 for all of them | for having the roof where it belongs |
| contact | +0.1 for all of them | for three wheels on the ramp, the loop and the ceiling |
| time | -0.3 for all 90 seconds | always |
| scrape | -0.5 a second | while the body touches anything |
| crash, staying on the roof | -0.2 each | |
| falling off | -1 | |

![Dashboard](../../results/runs/Course_s1/dashboard.png)

The entropy, a measure of how much the car still tries things out, rose out of its usual range instead of falling. The taught brain had begun with little of it, and most moments of a drive forgive more. The test runs without any.

**One seed.** That others pass as well has not been tested.

## Train it yourself

It needs the brains of all ten small levels, so [train those first](../training.md). Then:

```bash
make teach RUN=Taught_s1
make train RUN=Course_s1 CONFIG=configs/Course.yaml PARENT=Taught_s1
make eval RUN=Course_s1
make eval RUN=Course_s1 ARGS='--only practice'
make eval RUN=Course_s1 ARGS='--only more'
make eval RUN=Course_s1 ARGS='--only zigzag'
make critic RUN=Course_s1
make plots RUN=Course_s1
make video RUN=Course_s1
```

After `make showcase RUN=Course_s1` and `make build` the app has your brain: press **0** for the course, then **M** for sixty cars or **J** for a single one.

[All graphs of this run](../../results/runs/Course_s1/), and [its entry in the log of experiments](../experiments.md#course_s1).
