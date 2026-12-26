# Traffic

A road 9.6 m wide with nothing beside it but the abyss. A truck, 10 m long and 3.5 m high, drives ahead of the car at 4 m/s. On the other lane a bus comes the other way, at 6 m/s on the easiest difficulty and at 10 m/s on the hardest. The car has to fly over the truck,
not more than 4.5 m above its roof, and stop in a ring further down the road before the truck gets there. It has 15 seconds.

![The car flies over the truck and lands ahead of it](../media/traffic.webp)

**Passed at the first attempt.** The brain parks from 500 of 500 (100.0%, 99.2 to 100.0%) of the hardest starts, none of them ever used in training. It needs 80%. In brackets: the 95% Wilson interval.

![Over the truck, seen from the truck](../../results/runs/Traffic_s1/over_the_truck.png)

**[The film](../../results/runs/Traffic_s1/learning.mp4)** (a download) shows the same sixty starts for every brain, from the one that came from the [slot](slot.md) to the final one, and at the end single cars up close.

![Sixty cars](../../results/runs/Traffic_s1/crowd.png)

## It really overtakes

In [the video that inspired this project](https://www.youtube.com/watch?v=jnKVe2eIlGo) the cars followed the truck instead of overtaking it, and a reward for height without a limit sent them into space. Neither happens here, because overtaking counts only through a gate that rides on the truck, and nothing above it is paid.

- **One low arc.** The middle of the car passes 1.7 m above the truck's roof, between 1.0 and 2.7 m in all fifty recorded drives, at 20 m/s.
- **It lands 22 m in front of the truck**, brakes, and stands in the ring after 6.7 s, 0.18 m from its middle. The scripted pilot needs 11 s.
- **It leaves the bus at least 1.3 m of room at the side**, and 0.9 m on the easiest difficulty, where the bus is slow and the two meet on the ground.
- **In 0 of 500 hard drives the body touched anything.**

## It forgot the slow bus, and found it again

The difficulty follows success, so after 5.85M steps the car only ever met the fastest bus. After 9.6M steps the brain parked from 100 of 100 hard starts, but from only 6 of 100 easy ones. On its
way down it drifted towards the other lane. The fast bus has gone by then; the slow one is just there. Later its path stayed in its own lane, and from 12.8M steps on it managed every difficulty again. The final brain parks from 500 of 500 (100.0%, 99.2 to 100.0%) of the easiest starts and
500 of 500 (100.0%, 99.2 to 100.0%) of the medium ones.

A slow bus is not an easier version of a fast one. It is another situation, and what is not practised gets lost, even within one level.

![Dashboard](../../results/runs/Traffic_s1/dashboard.png)

## How it learnt

Before any training on this level, luck got the brain of the slot over the truck from 1 of 400 (0.2%, 0.0 to 1.4%) of the usual starts. Half of them succeeded after 2.65M steps, nine in ten after
3.55M, a little faster than expected. First came the way down in front of the truck, then the flight over it, last the climb behind it:

![From where each brain finds the way](../../results/runs/Traffic_s1/learnt_backwards.png)

In the bottom row one can see the slow bus being forgotten.

![Fifty flights from above and from the side](../../results/runs/Traffic_s1/trajectories.png)

## How it was trained

The same network, controls and PPO settings as on the levels before, starting from the brain that passed the slot. The run lasted 19.2M steps, 62 minutes with a second run beside it. 70% of the training drives start further on: climbing behind the
truck, above it, coming down in front of it, or close to the ring, with the traffic where it would be by then. Tests never contain them.

| Reward | Weight | When |
|---|---|---|
| success | +1 | parked for one second in the ring |
| centre | up to +0.3 | together with success: all of it in the middle of the ring |
| progress | +0.4 for the whole way | half of it towards the gate above the truck, half towards the ring. The gate drives on, so following it earns nothing |
| through | +0.2, once | for passing above the truck |
| time | -0.3 for all 15 seconds | always |
| scrape | -0.5 a second | while the body touches anything |
| crash, staying on the roof | -0.35 each | |
| falling off | -1 | |

**One seed.** That others pass as well has not been tested. The truck always drives at 4 m/s, and the bus was tested at 6, 8 and 10 m/s only.

## Train it yourself

It starts from the brain of the slot, so [train that first](../training.md).

```bash
make train RUN=Traffic_s1 CONFIG=configs/Traffic.yaml PARENT=Slot_s1
make eval RUN=Traffic_s1
make eval RUN=Traffic_s1 ARGS='--only practice'
make plots RUN=Traffic_s1
make video RUN=Traffic_s1
```

After `make showcase RUN=Traffic_s1` and `make build` the app has your brain: press **9** for the traffic, then **M** for sixty cars.

[All graphs of this run](../../results/runs/Traffic_s1/), and [its entry in the log of experiments](../experiments.md#traffic_s1).
