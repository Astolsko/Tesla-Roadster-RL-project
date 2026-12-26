# Car park

Four rows of parked cars reach from one edge of the platform to the other. There is one free bay, in the second row. The car has to fly over the first row, come down between two parked cars and stop with all of it between the lines, within 25 seconds. The bay is
2.9 m wide and 5.4 m long, the car 1.86 m and 4.06 m. On the easiest difficulty the bays on both sides are free as well, on the hardest there is 1 m to the next car on each side.

![The car lands in the only free bay](../media/car-park.webp)

**Passed at the first attempt.** The brain parks from 479 of 500 (95.8%, 93.7 to 97.2%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.

![One drive in one picture](../../results/runs/CarPark_s1/sequence.png)

**[The film](../../results/runs/CarPark_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from the [wall jump](wall.md) to the final one, and at the end single cars up close.

## It flies straight there, and lands backwards

In [the video that inspired this project](https://www.youtube.com/watch?v=jnKVe2eIlGo) the cars climbed in a high spiral that nobody needed. Here height earns nothing. The cars fly 2.6 m high, never above 3.2 m, and straight at the bay. They park after
5.3 s, 0.05 m from the middle of the bay; the scripted pilot needs 9 s.

![Fifty flights](../../results/runs/CarPark_s1/trajectories.png)

**And it turns round in the air.** In 48 of 48 recorded flights that parked, the car swings its nose back above the parked cars, brakes with its main rocket and lands facing where it came from, as in the picture at the top. The main rocket is its strongest brake that way.
Nobody showed it that: all its practice starts faced forwards. And nobody told it that the bay may be used either way round.

## Where it still fails

**All 21 failures on the hardest difficulty are the same one.** In every recorded flight the car comes in from the left, over the corner of the car that is parked there, and turns into the bay on the last metres. From the far left it comes in too slanted and clips that car. More than 8 m
to the left of the middle it parks from 59 of 79 (74.7%, 64.1 to 83.0%) of the starts, from everywhere else from 420 of 421 (99.8%, 98.7 to 100.0%).

**It knows this one bay, not free bays in general.** The free bay is the same in every drive, here and on the full course. A car that had to find it first would need other training.

## The whole flight came first, its parts later

On the levels before, the way was learnt from its end back to its start. Not here. The brain of the wall jump could already fly over an obstacle and land, so half of the usual starts succeeded after 1.55M steps, nine in ten after
2.50M. Catching the car from odd places above the bay, where a usual flight never gets, took until the end:

![From where each brain finds the way](../../results/runs/CarPark_s1/learnt_backwards.png)

The bay had its smallest room after 6.40M steps, and every brain from 2.4M steps on passes the level.

![Dashboard](../../results/runs/CarPark_s1/dashboard.png)

## How it was trained

The same network, controls and PPO settings as on the levels before. It starts from the brain that passed the wall jump, not from the newest one, because measured beforehand it was by far the best at this: the brain of the [slot](slot.md) drove backwards out of the bay even from a perfect place in it. The run lasted
19.2M steps, 58 minutes with a second run beside it. 70% of the training drives start further on: climbing, above the row in front, coming down, or in the bay. Tests never contain them.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second, with the whole car between the lines |
| centre | up to +0.3 | together with success: all of it in the middle of the bay |
| progress | +0.4 for the whole way | |
| align | +0.1 | for pointing along the bay within 8 m of it; given back when it turns away again |
| time | -0.5 for all 25 seconds | always |
| scrape | -0.5 a second | while the body touches anything |
| crash, staying on the roof | -0.35 each | |
| falling off | -1 | |

**One seed.** That others pass as well has not been tested.

## Train it yourself

It starts from the brain of the wall jump, so [train that first](../training.md).

```bash
make train RUN=CarPark_s1 CONFIG=configs/CarPark.yaml PARENT=Wall_s1
make eval RUN=CarPark_s1
make eval RUN=CarPark_s1 ARGS='--only practice'
make plots RUN=CarPark_s1
make video RUN=CarPark_s1
```

After `make showcase RUN=CarPark_s1` and `make build` the app has your brain: press **8** for the car park, then **M** for sixty cars.

[All graphs of this run](../../results/runs/CarPark_s1/), and [its entry in the log of experiments](../experiments.md#carpark_s1).
