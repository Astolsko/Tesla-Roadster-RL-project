# Results

Every graph and film of the project: 624 pictures and 13 films. What they mean is explained in the [docs](../docs/README.md), level by level. GitHub does not play films that are kept in a repository: open one and choose *View raw* to download it.

## All runs

Every run has a page with its settings, its results and all of its graphs. Success: test drives that parked, of 500 from the hardest starts, none of which training ever used. In brackets: the 95% Wilson interval.

| Run | Level | What was special | Began with | Training | Success on hard | |
|---|---|---|---|---|---|---|
| [`Drive_s1`](runs/Drive_s1/) | [Drive](../docs/levels/drive.md) | the settings that won, seed 1 | nothing | 6.4M steps, 10 min | 500 of 500 (99.2 to 100.0%) | [film](runs/Drive_s1/learning.mp4) |
| [`Drive_s2`](runs/Drive_s2/) | [Drive](../docs/levels/drive.md) | the same with seed 2 | nothing | 6.4M steps, 15 min | 500 of 500 (99.2 to 100.0%) |  |
| [`Drive_s3`](runs/Drive_s3/) | [Drive](../docs/levels/drive.md) | the same with seed 3 | nothing | 6.4M steps, 15 min | 498 of 500 (98.6 to 99.9%) |  |
| [`Drive_s1_10min`](runs/Drive_s1_10min/) | [Drive](../docs/levels/drive.md) | the first training of all: the car dives at the goal | nothing | 6.2M steps, 11 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Drive_s1_10min_crash`](runs/Drive_s1_10min_crash/) | [Drive](../docs/levels/drive.md) | a crash costs more than waiting | nothing | 6.4M steps, 16 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Drive_s1_10min_time`](runs/Drive_s1_10min_time/) | [Drive](../docs/levels/drive.md) | waiting costs little | nothing | 6.4M steps, 16 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Drive_s1_10min_landing`](runs/Drive_s1_10min_landing/) | [Drive](../docs/levels/drive.md) | a little reward for every wheel on the ground | nothing | 6.4M steps, 11 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Drive_s1_10min_rocketsoff`](runs/Drive_s1_10min_rocketsoff/) | [Drive](../docs/levels/drive.md) | a rocket fires only on a positive command | nothing | 6.4M steps, 10 min | 453 of 500 (87.7 to 92.9%) |  |
| [`Drive_s1_10min_centre`](runs/Drive_s1_10min_centre/) | [Drive](../docs/levels/drive.md) | the middle of the ring pays more | nothing | 6.4M steps, 15 min | 500 of 500 (99.2 to 100.0%) |  |
| [`Drive_s1_10min_approach`](runs/Drive_s1_10min_approach/) | [Drive](../docs/levels/drive.md) | paid for approaching, never charged for driving away | nothing | 6.4M steps, 15 min | 500 of 500 (99.2 to 100.0%) |  |
| [`Drive_s1_10min_approach4`](runs/Drive_s1_10min_approach4/) | [Drive](../docs/levels/drive.md) | the same at four times the weight: **the car cheats** | nothing | 6.4M steps, 16 min | 0 of 500 (0.0 to 0.8%) | [film](runs/Drive_s1_10min_approach4/learning.mp4) |
| [`Drive_s1_10min_signed4`](runs/Drive_s1_10min_signed4/) | [Drive](../docs/levels/drive.md) | its twin, which is charged for driving away | nothing | 6.4M steps, 16 min | 499 of 500 (98.9 to 100.0%) |  |
| [`Zigzag_s1`](runs/Zigzag_s1/) | [Zigzag](../docs/levels/zigzag.md) | through the pillars | [`Drive_s1`](runs/Drive_s1/) | 19.2M steps, 37 min | 486 of 500 (95.4 to 98.3%) | [film](runs/Zigzag_s1/learning.mp4) |
| [`Loop_s1`](runs/Loop_s1/) | [Ramp and loop](../docs/levels/loop.md) | round the loop | [`Drive_s1`](runs/Drive_s1/) | 19.2M steps, 47 min | 500 of 500 (99.2 to 100.0%) | [film](runs/Loop_s1/learning.mp4) |
| [`Wall_s1`](runs/Wall_s1/) | [Wall jump](../docs/levels/wall.md) | over the wall, from Drive's brain | [`Drive_s1`](runs/Drive_s1/) | 19.2M steps, 56 min | 497 of 500 (98.3 to 99.8%) | [film](runs/Wall_s1/learning.mp4) |
| [`Wall_s1_scratch`](runs/Wall_s1_scratch/) | [Wall jump](../docs/levels/wall.md) | the same from nothing | nothing | 19.2M steps, 56 min | 490 of 500 (96.4 to 98.9%) |  |
| [`Roll_s1_first`](runs/Roll_s1_first/) | [Barrel roll](../docs/levels/roll.md) | first attempt | [`Wall_s1`](runs/Wall_s1/) | 8.9M steps, 27 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Roll_s1_patience`](runs/Roll_s1_patience/) | [Barrel roll](../docs/levels/roll.md) | drives that get nowhere are cut off | [`Wall_s1`](runs/Wall_s1/) | 8.7M steps, 27 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Roll_s1_crash`](runs/Roll_s1_crash/) | [Barrel roll](../docs/levels/roll.md) | a cheaper crash | [`Wall_s1`](runs/Wall_s1/) | 9.8M steps, 32 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Roll_s1_crash_late`](runs/Roll_s1_crash_late/) | [Barrel roll](../docs/levels/roll.md) | the same, from the brain of the first attempt | [`Roll_s1_first`](runs/Roll_s1_first/) | 9.8M steps, 32 min | 0 of 500 (0.0 to 0.8%) |  |
| [`Roll_s1`](runs/Roll_s1/) | [Barrel roll](../docs/levels/roll.md) | **the car can see whether it has rolled** | [`Wall_s1`](runs/Wall_s1/) | 28.8M steps, 73 min | 500 of 500 (99.2 to 100.0%) | [film](runs/Roll_s1/learning.mp4) |
| [`Roll_s1_dear`](runs/Roll_s1_dear/) | [Barrel roll](../docs/levels/roll.md) | the same with a dearer crash | [`Wall_s1`](runs/Wall_s1/) | 28.8M steps, 76 min | 481 of 500 (94.1 to 97.6%) |  |
| [`Ceiling_s1`](runs/Ceiling_s1/) | [Ceiling](../docs/levels/ceiling.md) | upside down on the ceiling | [`Roll_s1`](runs/Roll_s1/) | 40.0M steps, 108 min | 500 of 500 (99.2 to 100.0%) | [film](runs/Ceiling_s1/learning.mp4) |
| [`Hole_s1`](runs/Hole_s1/) | [Hole](../docs/levels/hole.md) | through the hole | [`Roll_s1`](runs/Roll_s1/) | 19.2M steps, 45 min | 500 of 500 (99.2 to 100.0%) | [film](runs/Hole_s1/learning.mp4) |
| [`Slot_s1`](runs/Slot_s1/) | [Slot](../docs/levels/slot.md) | on its side through the slot | [`Hole_s1`](runs/Hole_s1/) | 40.0M steps, 87 min | 500 of 500 (99.2 to 100.0%) | [film](runs/Slot_s1/learning.mp4) |
| [`CarPark_s1`](runs/CarPark_s1/) | [Car park](../docs/levels/car-park.md) | into the only free bay | [`Wall_s1`](runs/Wall_s1/) | 19.2M steps, 58 min | 479 of 500 (93.7 to 97.2%) | [film](runs/CarPark_s1/learning.mp4) |
| [`Traffic_s1`](runs/Traffic_s1/) | [Traffic](../docs/levels/traffic.md) | over the truck | [`Slot_s1`](runs/Slot_s1/) | 19.2M steps, 62 min | 500 of 500 (99.2 to 100.0%) | [film](runs/Traffic_s1/learning.mp4) |
| [`Taught_s1`](runs/Taught_s1/) | all small levels | one brain, taught by the ten that passed the levels | ten teachers | 6.0M steps, 25 min | tested on all levels, see its page |  |
| [`Course_s1`](runs/Course_s1/) | [Full course](../docs/levels/course.md) | the full course | [`Taught_s1`](runs/Taught_s1/) | 90.0M steps, 153 min | 493 of 500 (97.1 to 99.3%) | [film](runs/Course_s1/learning.mp4) |

The runs with 0 of 500 are not mistakes in this table. They are the attempts that failed, and what they taught is in the [report](../docs/report.md#what-went-wrong-and-what-it-taught-us).

## Runs compared

| | |
|---|---|
| [`level_comparison`](comparisons/level_comparison.png) | success and training time of all levels |
| [`learning_curves`](comparisons/learning_curves.png) | held-out success on every level as training goes on |
| [`one_brain_for_all`](comparisons/one_brain_for_all.png) | the one brain that can do everything, beside the ten that were trained on one level each |
| [`retention_matrix`](comparisons/retention_matrix.png) | what each brain can do on all the other levels |
| [`seed_comparison`](comparisons/seed_comparison.png) | Drive with three seeds |
| [`transfer_benefit`](comparisons/transfer_benefit.png) | the wall jump, begun with Drive's brain and with nothing |
| [`ablation_controls`](comparisons/ablation_controls.png) | what a rocket should do when the brain has no opinion |
| [`ablation_centre`](comparisons/ablation_centre.png) | what paying for the middle of the ring does |
| [`ablation_reward`](comparisons/ablation_reward.png) | a reward that can be cheated, and one that cannot |
| [`ablation_failure`](comparisons/ablation_failure.png) | where cars try the barrel roll, and where they manage it |
| [`ablation_roll_seen`](comparisons/ablation_roll_seen.png) | what the critic thinks when the car can see its roll, and when it cannot |

![What each brain can still do](comparisons/retention_matrix.png)

## What luck manages before any training

| | |
|---|---|
| [`parked_by_luck`](luck/parked_by_luck.png) | Drive: parking, for different meanings of "no opinion" |
| [`through_the_pillars_by_luck`](luck/through_the_pillars_by_luck.png) | Zigzag |
| [`round_the_loop_by_luck`](luck/round_the_loop_by_luck.png) | Ramp and loop |
| [`over_the_wall_by_luck`](luck/over_the_wall_by_luck.png) | Wall jump |
| [`on_the_ceiling_by_luck`](luck/on_the_ceiling_by_luck.png) | Ceiling |
| [`through_the_hole_by_luck`](luck/through_the_hole_by_luck.png) | Hole |
| [`through_the_slot_by_luck`](luck/through_the_slot_by_luck.png) | Slot |
| [`in_the_bay_by_luck`](luck/in_the_bay_by_luck.png) | Car park |
| [`over_the_truck_by_luck`](luck/over_the_truck_by_luck.png) | Traffic |
| [`on_the_course_before_training`](luck/on_the_course_before_training.png) | Full course |

## The groundwork

| | |
|---|---|
| [`manoeuvres`](manoeuvres/manoeuvres.png), [film](manoeuvres/manoeuvres.mp4) | scripted pilots prove what the car can do |
| [`benchmark`](benchmark/benchmark.png) | the fastest way to train on a Mac mini M4 |
| [`reward_curve`](installation-check/reward_curve.png), [against minutes](installation-check/reward_curve_wallclock.png) | Unity's own 3DBall example learns, so the installation works |
| [`map`](course/map.png) | the full course from above, and [pictures of all levels](../docs/levels/README.md) |

## About these files

The graphs have 300 dpi. Those with few colours were saved with a palette of 256, which makes them much smaller and looks the same. Graphs show what was measured: none is cropped or smoothed without saying so. The brains and the raw numbers are not in this repository. [Your own runs](../docs/training.md) will leave you all of it.
