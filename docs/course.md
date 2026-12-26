# The full course

Seven obstacles in a row. Sixty cars set off together for the same parking bay, and each has 90 seconds.

![Map of the course](../results/course/map.png)

![The course from the air](../results/course/Course.png)

In the app press **0**. The camera moves with the mouse, and C changes the view. **N** shows the scripted pilot, **M** sends sixty cars with a brain that [you have trained](training.md).

## What is on it

The goals count only in this order, so flying straight to the end is worth nothing.

| | Obstacle | What the car must do | How tight | Learnt on |
|---|---|---|---|---|
| 1 | Zigzag | get through three rows of pillars | gaps of 3.8 m for a car 1.86 m wide | [Zigzag](levels/zigzag.md) |
| 2 | Ramp and loop | take the ramp, then drive all the way round the loop | 7.5 m radius, so 15 m up | [Ramp and loop](levels/loop.md) |
| 3 | Wall | jump it | 3.5 m high | [Wall jump](levels/wall.md) |
| 4 | Ceiling | roll over in the air, stick to it, drive to the marker, let go | 12 m up | [Ceiling](levels/ceiling.md) |
| 5 | Hole | fly through | 3.8 x 2.6 m | [Hole](levels/hole.md) |
| 6 | Slot | fly through on its side | 1.7 m wide, narrower than the car | [Slot](levels/slot.md) |
| 7 | Car park | land in the only free bay | one bay, cars on all sides | [Car park](levels/car-park.md) |

The wall is slightly lower and the openings slightly larger than in the hardest version of the small levels, because all seven have to work in a row. **Moving traffic is not on the course**: it needs a long road of its own, so [Traffic](levels/traffic.md) stays a level by itself.

## How the cars got there

1. **One skill at a time.** Each of the [ten small levels](levels/README.md) started from a brain that already knew something useful, usually the one of an earlier level.
2. **A test for every level.** It counts as passed when its brain succeeds in 80% of 500 starts it has never seen, on the hardest setting (90% for Drive). All ten have passed.
3. **A pilot script first.** Before the cars trained on an obstacle, a scripted pilot had to get through it. That proves that it can be done, and that a failure is the brain's and not the course's. A pilot has solved the whole course in one go as well, from 500 of 500 starts.
4. **One brain for everything.** Every new level wiped out most of what a brain could do before. So before the course the ten brains that had passed the levels taught a new one: it drove, and they told it what they would do in its place. The pilot scripts taught it nothing.
5. **Then the full course.** In training seven drives in ten begin somewhere on the way, so all obstacles are practised from the first minute. The others begin at the start line, and so do all drives of the test. Four cars in ten go on practising the small levels, so that none is forgotten.

How well that worked, and where the car still fails, is on [the page of this level](levels/course.md).

## Changing it

The layout is code: `unity/Assets/Scripts/Levels/LevelCourse.cs`. After a change:

```bash
make course
make course-flights
make build
```

`make course` takes new pictures, draws the map and writes `configs/course_layout.json`, from which the graphs know where everything stands. `make course-flights` lets the scripted pilot drive the new course and records the moments at which practice drives begin. It fails if the pilot does not get to the end, and then `CoursePilot` needs a change as well. `make build` puts all of that into the app.

A brain only knows the course it has learnt on. So train a new one, as in the last step of [the way to the full course](training.md#the-whole-way-to-the-full-course).
