# Documentation

**Using it**

- [Installation](installation.md): what you need, and how to get from an empty Mac to the running app.
- [Playing](playing.md): all keys of the app, driving by hand, watching trained cars.
- [Training](training.md): how to train the brains yourself, from the first ten minutes to the full course, and how to try your own ideas.

**Understanding it**

- [How it works](how-it-works.md): the car, what the brain sees and does, rewards, PPO, practice starts, and how success is measured.
- [The code](code.md): what is where, how one step of the simulation runs, how to add a level.
- [The full course](course.md): map, rules and the seven obstacles.

**What came out**

- [Report](report.md): the whole project on one page, with everything that went wrong.
- [The levels](levels/README.md): an analysis of each level. How the car solves it, how it learnt that, and where it still fails.
  - Drive: [Drive](levels/drive.md), [Zigzag](levels/zigzag.md), [Ramp and loop](levels/loop.md)
  - Jump: [Wall jump](levels/wall.md), [Barrel roll](levels/roll.md)
  - Fly: [Ceiling](levels/ceiling.md), [Hole](levels/hole.md), [Slot](levels/slot.md)
  - Land: [Car park](levels/car-park.md), [Traffic](levels/traffic.md)
  - Everything: [Full course](levels/course.md)
- [Experiments](experiments.md): the log of every run, with its hypothesis and pass mark written down before it began.
- [Decisions](decisions.md): why things are built the way they are.
- [Results](../results/README.md): every graph and film.

These documents were written by Claude, Anthropic's AI model, while it built and ran the project. The numbers in the report and in the analysis of the levels were filled in by a program from the saved results, not typed.
