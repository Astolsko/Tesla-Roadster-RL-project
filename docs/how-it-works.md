# How it works

- [The car](#the-car)
- [What the brain sees](#what-the-brain-sees)
- [What the brain does](#what-the-brain-does)
- [What it is paid](#what-it-is-paid)
- [How it learns](#how-it-learns)
- [Difficulty that follows success](#difficulty-that-follows-success)
- [Practice starts: learning a trick backwards](#practice-starts-learning-a-trick-backwards)
- [One brain for everything](#one-brain-for-everything)
- [How success is measured](#how-success-is-measured)

## The car

One rigid body of 1,200 kg in Unity's physics engine, with four wheels that are rays with springs, and five rockets: one under each corner and one at the back. The corner rockets together lift 1.8 times the car's weight, the main rocket pushes with about 1 g.

- **There is no rocket on the roof.** Upside down nothing can hold the car up. It has to bring enough speed from below, and that is what makes the roll and the ceiling hard.
- **The wheels suck.** When at least two wheels touch a surface, the car is pressed onto it: not at all on the floor, with its own weight on a wall, with twice its weight on a ceiling. So it can drive round a loop and hang from a ceiling, and still take off from the ground.
- **A crash** is the body hitting something at 3 m/s or more. It ends the attempt. Slower touches are allowed.

Before any training, scripted pilots had to hover, jump a wall, roll and stick to a ceiling, 20 times each. That proves the car can do it with the same eight commands that the brain has.

![What scripted pilots can do with the car](../results/manoeuvres/manoeuvres.png)

## What the brain sees

89 numbers, about 17 times a second. They are the same on every level, so that a brain can go from one level to the next.

| | Numbers |
|---|---|
| Its place on the platform, velocity, where its nose and its roof point, spin | 15 |
| How many wheels touch the ground, steering angle | 2 |
| How far each spring is compressed, how fast each wheel spins | 8 |
| Where the goal is, seen from the car | 3 |
| Where the roof has to point at the goal | 3 |
| Where the nearest moving vehicle is, and how fast | 6 |
| 24 rays all around: how far to the next surface, and whether there is one | 48 |
| How far to the edge of the platform in four directions | 4 |

It gets no picture and no map. In the app **O** shows all of it live.

## What the brain does

Eight numbers between -1 and 1: throttle and brake, steering, the four corner rockets, the main rocket, and turning in the air. A rocket fires only on a positive number, so a brain without an opinion, which answers 0, stands still. That sounds like a detail. Four trainings failed before it was changed ([why](levels/drive.md#what-failed-first-and-what-changed)).

The brain itself is a small network: three layers of 256 units.

## What it is paid

The big reward is for success: +1 for standing in the ring, slow, upright, on at least three wheels, for a whole second. Everything else only shows the way there:

- **Progress is a signed difference.** Every metre closer earns, every metre further away costs the same. So driving back and forth earns nothing.
- **All help together is never worth more than success.** Otherwise the car would collect the help and leave the goal alone.
- **Time costs a little, a crash more, falling off most.** A crash has to cost more than waiting, or the car dives at its goal. It must not cost too much either, or the car never tries.

The weights are in `configs/rewards/`, one file per level, and every level's page explains its own.

## How it learns

By trial and error, with [PPO](https://arxiv.org/abs/1707.06347) from Unity's [ML-Agents](https://github.com/Unity-Technologies/ml-agents). 200 cars drive at once, in four copies of the app without windows, about three times faster than real time. After every 40,960 decisions, which take them four seconds, the network is nudged towards what turned out better than expected. All of that runs on the processor of a Mac mini M4:

![Speed for different numbers of processes and cars](../results/benchmark/benchmark.png)

PPO trains two networks: the **driver**, and a **critic** that learns to judge how good a situation is. The driver moves towards what the critic thinks more of. Asking the critic what it thinks turned out to be the best way to find out why something was not learnt.

The settings are common ones: batches of 2,048, a learning rate of 3e-4 that falls to 0 by the end of the run, a discount (gamma) of 0.995, clipping at 0.2. They are the same on all small levels. All of the effort went into what the car sees, what it is paid and where it starts, not into tuning these.

Two things were added around ML-Agents, without touching its learning: a trainer that also logs KL divergence, clip fraction, explained variance and more, and a faster way of handling its messages, which more than doubled the speed with the same numbers to the last bit.

## Difficulty that follows success

Every level has a difficulty from 0 to 1: how high the wall is, how small the hole. When 80% of the last 200 attempts succeeded, it rises by a tenth, below 40% it falls. So the car always works at the edge of what it can do.

There is a price. Once the difficulty has reached 1, the car only meets the hardest version, and some brains forget the easier ones.

## Practice starts: learning a trick backwards

No reward can teach what never happens. An untrained car never jumps a wall by luck: all four corner rockets would have to push hard at the same moment. So on every level but Drive, 70% of the training attempts start somewhere further on: in the air above the wall, in the middle of a roll, hanging from the ceiling, close to the goal.

The cars then learn the way backwards. First they learn to land, then to land from higher up, last to take off:

![Which part of the way each brain can do](../results/runs/Wall_s1/learnt_backwards.png)

From the outside nothing seems to happen for millions of steps, because no car arrives from the usual start. Practice attempts count in no success rate, and no test contains them.

## One brain for everything

Every new level wiped out most of what a brain could do before. But the course needs all the tricks at once. So one new brain was taught by the ten that had passed the levels: it drove on all levels, and in every situation the brain of that level said what it would do there (this is called DAgger, or policy distillation). 25 minutes later it could do everything they can.

Then it trained on the course by trial and error, while 40% of the cars went on practising the small levels.

The scripted pilots never taught a brain anything. They prove that a level can be done, and on the course they provide the places where practice begins.

## How success is measured

- **Starts that training never used.** They are drawn from a range of random seeds that the app refuses to train with.
- **Without randomness.** In training the brain explores, in the test it does not. That can be better or worse, and sometimes shows mistakes that the randomness had hidden.
- **500 starts on each difficulty** for the final brain, 100 for each brain saved on the way.
- **With its uncertainty.** Every success rate comes with its number of attempts and the 95% Wilson interval. 500 of 500 means "at least 99.2%", not "always".
- **In the physics it learnt.** Every run keeps the app it was trained with, and is tested in that.
- **Nothing was made easier to pass.** The definitions of success were fixed before the training. One became stricter later, when a brain had found a gap in it ([ceiling](levels/ceiling.md#the-first-check-was-too-easy)).
