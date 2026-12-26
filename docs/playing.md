# Playing

`make play` opens the app. Pick a level with its key, drive by hand, let the scripted pilot drive, or watch brains that you have trained. **H** shows all keys on the screen.

## Levels

| Key | Level | | Key | Level |
|---|---|---|---|---|
| **1** | [Drive](levels/drive.md) | | **6** | [Hole](levels/hole.md) |
| **2** | [Zigzag](levels/zigzag.md) | | **7** | [Slot](levels/slot.md) |
| **3** | [Wall jump](levels/wall.md) | | **8** | [Car park](levels/car-park.md) |
| **=** | [Barrel roll](levels/roll.md) | | **9** | [Traffic](levels/traffic.md) |
| **4** | [Ramp and loop](levels/loop.md) | | **0** | [Full course](levels/course.md) |
| **5** | [Ceiling](levels/ceiling.md) | | **-** | Free practice, without a goal |

## Driving by hand

| Key | |
|---|---|
| W, S | drive, brake and reverse |
| A, D | steer, and turn in the air |
| Space | the four corner rockets: lift |
| left Shift | the main rocket: forwards |
| arrow keys | tilt and roll in the air |
| F | hold the height, on or off |
| T | flight assist, which keeps the car level, on or off |
| R | new start |

The rockets are strong enough to fly, but upside down nothing holds the car up: there is no rocket on its roof.

## Trained cars

These need a brain. The repository has none, so [train one first](training.md); `make showcase RUN=<run>` followed by `make build` puts it into the app.

| Key | |
|---|---|
| M | sixty cars with the same brain, from different starts |
| J | one car |
| [ and ] | a brain with less or more training |
| G | a car that follows your mouse, on Drive |
| Tab | follow the leading car, or see all of them |
| O | what the car sees and does: its 24 rays, 89 inputs, 8 outputs |

A car that parks disappears, one that fails turns grey. The cars do not touch each other: sixty share one course, but each drives as if it were alone. That is also how they train.

## Without a brain

**N** lets the scripted pilot drive. It gets through every level and the whole course. No brain has ever learnt from it; it is there to prove that a level can be done.

## Camera

| | |
|---|---|
| Drag | look around |
| Scroll | zoom |
| C | next view |
| V | fly freely with W, A, S, D, Q and E, faster with Shift |
| B | back behind the car |
| P | pause |
| Esc | quit |
