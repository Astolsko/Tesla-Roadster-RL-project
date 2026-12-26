# The levels

The car learns one skill at a time, and at the end all of them in one drive. A level counts as passed when its brain succeeds in 80% of 500 starts that training never used, on the hardest difficulty; Drive, on which all others build, needs 90%. In brackets: the 95% Wilson interval.

| Group | Level | What the car has to do | On the hardest difficulty | Trained in | Starts from the brain of |
|---|---|---|---|---|---|
| **Drive** | [Drive](drive.md) | stop inside a ring | 500 of 500 (100.0%, 99.2 to 100.0%) | 10 min | nobody |
| | [Zigzag](zigzag.md) | get through four rows of pillars with gaps of 3.4 m | 486 of 500 (97.2%, 95.4 to 98.3%) | 37 min | Drive |
| | [Ramp and loop](loop.md) | drive all the way round a loop 15 m high | 500 of 500 (100.0%, 99.2 to 100.0%) | 47 min | Drive |
| **Jump** | [Wall jump](wall.md) | fly over a wall of up to 4 m and stop behind it | 497 of 500 (99.4%, 98.3 to 99.8%) | 56 min | Drive |
| | [Barrel roll](roll.md) | the same, with a full roll in the air | 500 of 500 (100.0%, 99.2 to 100.0%) | 73 min | Wall jump |
| **Fly** | [Ceiling](ceiling.md) | stick to a ceiling 12 m up, upside down, and land again | 500 of 500 (100.0%, 99.2 to 100.0%) | 108 min | Barrel roll |
| | [Hole](hole.md) | fly through a hole of 3.4 x 2.4 m in a wall | 500 of 500 (100.0%, 99.2 to 100.0%) | 45 min | Barrel roll |
| | [Slot](slot.md) | slip on its side through a slot narrower than the car | 500 of 500 (100.0%, 99.2 to 100.0%) | 87 min | Hole |
| **Land** | [Car park](car-park.md) | fly over parked cars into the only free bay | 479 of 500 (95.8%, 93.7 to 97.2%) | 58 min | Wall jump |
| | [Traffic](traffic.md) | fly over a moving truck, keep clear of a bus, stop on the road ahead | 500 of 500 (100.0%, 99.2 to 100.0%) | 62 min | Slot |
| **Everything** | [Full course](course.md) | seven of these obstacles in one drive | 493 of 500 (98.6%, 97.1 to 99.3%) | 153 min | [all ten](course.md#one-brain-for-everything) |

The code, the graphs and the names of the runs use one word for each: `Drive`, `Zigzag`, `Loop`, `Wall`, `Roll`, `Ceiling`, `Hole`, `Slot`, `CarPark`, `Traffic`, `Course`.

| | | |
|---|---|---|
| ![Drive](../../results/course/Drive.png)<br>[Drive](drive.md) | ![Zigzag](../../results/course/Zigzag.png)<br>[Zigzag](zigzag.md) | ![Ramp and loop](../../results/course/Loop.png)<br>[Ramp and loop](loop.md) |
| ![Wall jump](../../results/course/Wall.png)<br>[Wall jump](wall.md) | ![Barrel roll](../../results/course/Roll.png)<br>[Barrel roll](roll.md) | ![Ceiling](../../results/course/Ceiling.png)<br>[Ceiling](ceiling.md) |
| ![Hole](../../results/course/Hole.png)<br>[Hole](hole.md) | ![Slot](../../results/course/Slot.png)<br>[Slot](slot.md) | ![Car park](../../results/course/CarPark.png)<br>[Car park](car-park.md) |
| ![Traffic](../../results/course/Traffic.png)<br>[Traffic](traffic.md) | ![Full course](../../results/course/Course.png)<br>[Full course](course.md) | |

![Success and training time of all levels](../../results/comparisons/level_comparison.png)
