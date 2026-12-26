# Design decisions

Why things are built the way they are, newest last. The project began with a written plan: the car, the levels, the starting values for rewards and training, and strict rules for measuring. This page lists where that plan left something open or had to be departed from, and why. It was kept by Claude; "I" is Claude,
"the owner" is Abul, whose project it is, and "the video" is [AI Learns to Fly a Car](https://www.youtube.com/watch?v=jnKVe2eIlGo) by Code Bullet, which inspired it.

## Car physics

| Decision | Why |
|---|---|
| **Suction depends on the car's angle: `weight x (1 - up.y)`.** None on the floor, 1x the weight on a wall, 2x on a ceiling. The wheels are always pressed on with exactly the car's weight. | The plan asks for suction strong enough to hold the car upside down, which is more than its weight. The same force on the floor would beat the 1.8x thrusters, and the car could never take off. |
| **Corner thrusters sit 0.9 m from the centre line.** The scripted test ceiling is 12 m high. | A planar study: the lowest ceiling the car can reach wheels-up is 8.7 m with 0.9 m, but 10.7 m with 0.7 m. |
| **A crash is the body hitting something at 3 m/s or more**, measured at the point of impact. It ends the episode. | The plan gives the penalty but not the threshold. Slower touches are allowed, so careful landings are not punished. |
| **Body contacts count only if they carry force.** | Speculative collision detection, which the plan asks for, also reports surfaces the car merely passes near: at 15 m/s even the road 36 cm below. |
| **Engine braking fades out as the throttle opens.** On wheels alone the car reaches 15.9 m/s. | Letting go of the throttle should slow the car, but a fixed drag held it to 8.4 m/s. |
| **Steering narrows with speed** to what the tyres can hold (14 m/s²). | Full lock at speed would only make it slide. |

## What the brain sees

| Decision | Why |
|---|---|
| **Velocity and spin are in the car's own frame.** Position, forward and up stay in arena axes. | Goal and obstacle are already in the car's frame. The brain then never has to learn to rotate one into the other. |
| **Goal offset is squashed: `offset / (10 m + distance)`.** | Parking needs sub-metre detail near the goal. Dividing by the largest distance on any level would lose it. |
| **The 24 rays are denser straight ahead**, and no direction is more than 41.5 degrees from a ray. | Seeing the edge of a hole needs finer spacing than knowing a wall is there. |
| **Running out of time is treated as an interruption**, not as an ending with value zero. | It is not a consequence of the last action. The time penalty still applies. |

## Tooling

| Decision | Why |
|---|---|
| **The scene, prefab and materials are generated on every build and not committed.** | They can never be out of step with the code. |
| **A `Proving` arena exists besides the training levels**: a 4 m wall and a 12 m ceiling. | The scripted manoeuvres need both, and it is where a person can practise. |
| **CoreFoundation is preloaded for grpcio** instead of installing the fallback version. | The pinned grpcio uses CoreFoundation without linking to it, which fails on conda's Python. An older version does not exist for this Mac. |

## The car's new look

| Decision | Why |
|---|---|
| **A low roadster in the spirit of a Tesla Roadster, but an original shape.** Smooth body swept from curves, small cabin, 60 cm wheels inside their arches. No badge, and no model was downloaded. | The owner asked for that look. The plan forbids downloading or imitating a real brand's model. |
| **The collision shape follows the body: five boxes, with the nose and tail raised.** | The car is now 1.86 m wide and 0.96 m tall. Without the raised lips its nose would scrape a 12 degree ramp and strike the loop. |
| **Every manoeuvre and physics test was run again with the new shape.** | A new shape is new physics. The pilots still pass 80 of 80. |

## More obstacles

| Decision | Why |
|---|---|
| **All arenas exist from here on, for playing.** Nothing is trained on one before a scripted pilot has got through it, as the plan asks. | The owner asked for more obstacles. So far pilots exist for driving, wall, roll and ceiling only. |
| **Two extra levels: a zigzag between pillars, and a ramp with a loop.** | The final course has a loop, and no level in the plan teaches one. The zigzag is the first thing the car must steer around. |
| **A level can have several goals that count only in order**, each worth an equal share of the progress reward. Gates are wide: the car may cross anywhere in them. | Flying straight to the end must be worth nothing. |
| **The ceiling is see-through.** | It would hide the cars from the cameras above it. |
| **The camera is free**: six views, drag to look around, scroll to zoom, and free flight. | The owner asked for it. |

## The rockets' controls

| Decision | Why |
|---|---|
| **A rocket fires only on a positive command: `thrust = max(0, a)`.** The plan says "mapped to [0, 1]" and leaves open how. Until 2026-12-23 it was `(a + 1) / 2`. | A new brain answers about 0 to everything and explores around that. At half power this meant 0.9 times the car's weight of lift and half a g forward. An untrained car had three wheels down 4% of the time, and parked in 0 of 400 tries from right beside the goal. With the new rule it parks in 93 of 400. Four training runs failed on this, and the fifth, with nothing else changed, parked in 453 of 500 of the hardest held-out starts. |
| **The price: flying is harder to discover.** Hovering takes +0.56 on all four corner rockets instead of +0.11. | Drive is about driving. From Wall on, the reward for height has to lead there. |
| **The controls have a version number**, kept with every run. Showing, continuing from or installing a brain of another version is refused. | Such a brain would drive badly without any error. Evaluation is safe, because every run keeps its own app. |
| **Training episodes can start close to the goal** (`practice`, a share of the episodes; 0 everywhere so far). Evaluation refuses it, and such episodes count neither for the difficulty nor in the graphs. | It measures how often luck finds the goal, which is how the cause above was found. Later levels may need it for learning. |

## Training and measuring

| Decision | Why |
|---|---|
| **ML-Agents' message handling is replaced while it runs** (`python/rocketcar/quick.py`). The clone stays untouched. | It decoded every message twice in pure Python and shuffled its buffer one element at a time. Training runs 2.1x faster with the same numbers to the last bit, which `tests/test_quick.py` checks. |
| **Explained variance uses the critic's real predictions**, recovered as returns minus advantages. | ML-Agents 4.1.0 stores the predictions and the returns under the same key, so the predictions are overwritten. Taken at face value, every critic would look perfect. The same mistake means that clipping of the value loss never acts. The learning is left as it is, because the plan wants stock PPO. |
| **`ppo_diag` copies the defaults that ML-Agents gives by trainer name.** | It lets the schedules of beta and epsilon follow the learning rate's only for trainers called `ppo` or `poca`. |
| **Entropy is given per action**, in nats. A new policy starts at 1.42. | That is how ML-Agents reports it. |
| **Each run keeps the build it started with** (`builds/kept/`). Evaluation and resuming use the same one. | `make build` may then be used at any time, and old brains are always tested in the physics they learnt. APFS shares the disk space. |
| **Seeds from 2,000,000,000 belong to evaluation.** The app refuses to train with them, and draws its starts from a range that training never touches. The final brain gets other seeds than the checkpoints. | Held-out starts must be held out by construction, not by care. |
| **An evaluation pays each drive by the weights its run was trained with**, not by those in `configs/`. | Until 2026-12-23 it used the weights inside the app, so the reward columns of runs with changed weights were wrong. Success never depended on them. |
| **A drive that is over before its first decision is not counted or reported.** Its car starts again at once. | About 3 in 1,000 practice starts on Ceiling hit the ceiling within 0.04 s. ML-Agents does not report such an end to Python, so an evaluation that counted it waited for ever. The brain had no say in it. No test start is ever like that: those begin standing on the floor. |
| **When a rule gets stricter after a training, the run is judged again by it** (`rocketcar.evaluate --judge-by-today`). The results by the old rule stay in `data/judged_by_<app>/`, and `meta.json` says which app judged. | Otherwise a brain would keep a result for something easier than the level now asks for. |
| **In an evaluation every car plays the same number of episodes.** | Otherwise quick failures would be counted more often than slow successes. |
| **In Drive a crash costs 0.6, not the 0.1 to 0.3 of the plan's starting weights.** | At 0.2 the first run learnt to dive at the goal and crash there in 500 of 500 held-out starts, because waiting costs up to 0.5. A crash must cost more than waiting and less than never setting off. A test now guards that order. |
| **In Drive parking near the middle of the ring pays up to 0.3 more (`centre`).** The plan lists no extra terms for Drive. The definition of success is unchanged. | When any place in the ring paid the same, the brain aimed for its near edge, and 47 of 500 cars stopped just outside. With it, on the same starts, the farthest of 500 stopped 1.15 m from the middle, well inside the 2 m. Dense rewards still add up to less than success (0.8). |
| **Value calibration leaves out episodes that ran out of time, and keeps one step in 200.** | Their rewards were cut off, and the critic rightly expects more. Keeping four steps of every episode, as the first runs did, would write 260 MB in a run of three hours. |
| **A run may change single reward weights for itself** (`--reward crash=-0.6`). The weights it used are saved with it. `configs/rewards/` changes only when a value has won. | It keeps "one change per run" honest, and two ideas can be tried at the same time. |
| **A break in a run is not training time**, and steps after the last saved brain are left out of the graphs. | A resumed run repeats those steps. Counting ten hours of nothing would spoil every graph over time. |
| **The reward graph shows `Task/Reward`**, which equals ML-Agents' cumulative reward unless training has practice starts. | Episodes that start close to the goal would lift the average. |
| **Fuel is measured in seconds of hovering.** | One number for nine different actuators, and easy to picture. |
| **The film of Drive shows brains after about 0, 1, 2, 5 and 10 minutes**, with sixty cars instead of fifty. The plan also names 20, 60 and 120 minutes. | Drive's whole training takes ten minutes, and most of the learning happens in the first five. `make video` films longer runs at 20, 60 and 120 minutes as well. Sixty cars is what the crowd view shows everywhere. |
| **"Healthy ranges" in the PPO graphs are rules of thumb**, and the gradient norm has none. | There is no standard for them. The graphs say so. |
| **The crowd view runs brains with a small reader of its own.** Official results always come from onnxruntime. | A brain can then be watched while it trains, without Python or a rebuild. A test compares both. |

## The wall

| Decision | Why |
|---|---|
| **70% of Wall's training episodes start further on**: somewhere along a good flight over the wall, or close to the goal. Tests never do, and such episodes count neither for the difficulty nor in the graphs. | By luck no car ever leaves the ground on Wall (0 of 400 tries with a new brain, 0 of 400 with Drive's), and no reward can teach what never happens. |
| **Height is paid only for a new record**, within 15 m of the wall, up to a metre above its top. | The plan asks for a capped reward for height near the wall. Paid like this it can be earned once, so neither hopping nor hovering pays. |
| **Going round the wall ends the episode as a fall**, with a term of its own (-1). | The wall is as wide as the platform, so going round means flying over the abyss. The plan asks for a penalty; a car that goes round has not jumped the wall and must not count as a success either. |
| **There is no separate reward for stopping quickly**, which the plan lists for Wall. | The time cost, the discounting and `centre` already pay for it, and Drive's brain knows how to stop. |
| **On Wall a crash and tipping over cost 0.6**, more than the plan's starting values. | Waiting in front of the wall costs 0.48 (discounted, for ever), and giving up must never be cheaper than that. A failed attempt that got to the top of the wall is still worth more than waiting. |
| **Roll counts parking as success only after a full roll**, made in the flight that crosses the wall and ended on the wheels. A full roll is 335 degrees: one turn, less the 25 degrees of tilt that a landing is allowed anyway. The body may touch nothing meanwhile. | The plan asks for "the same jump with one full roll". Without this rule a car that jumps as on Wall would pass, and tumbling over the ground or over the top of the wall would count as a roll. |
| **On Roll half of the practice episodes start in the middle of the roll**, with the part done so far counted. The others start on the climb, or behind the wall with the roll done. | Upside down nothing can hold the car up, so it has to shoot up, roll for 1.5 s and land, all in one go. Luck does not find that. |
| **On Roll a car can see whether its roll still lies ahead**: the three inputs for the direction of its roof are 0 until it has been upside down, then they point up like the goal. | A full turn ends as it began. Without this the critic valued cars with and without a roll almost alike, and four trainings failed on that ([experiments](experiments.md)). Still 89 inputs, and nothing changes on the other levels. |
| **On Roll the roll earns up to 0.4 at the landing**, progress 0.4 and height 0.2 instead of 0.5 and 0.3. | The plan pays the roll only on a clean landing. Together the three stay at the success bonus. Rolling pays as soon as one roll in five succeeds, so a car that still crashes a lot keeps trying. |
| **On Ceiling the car earns for turning over below the ceiling and for having its wheels on it, and gives both back if it lets go before the marker.** | The plan asks for "correct orientation close to the ceiling" and "sustained ceiling contact". Paid like this, hopping up and down earns nothing, holding on does, and everything the reward depends on can be seen by the car. |
| **On Ceiling the marker counts only after a second on the ceiling without a break**: at least 3 wheels on it, upside down within 25 degrees. The time and the tilt are those that a landing needs. | My first check only asked for wheels on the ceiling at the marker. The first brain passed it on 500 of 500 hard starts, but it tapped the ceiling for a quarter of a second in flight. The plan says "stick to the ceiling, drive to a marker" and "sustained ceiling contact", so the check was too easy, not the level. The same brain passes the strict one as well. |
| **On Ceiling a crash costs 0.25**, not 0.6 as on Wall. | On Roll the car learnt the roll quickly at a price of 0.2 and hardly tried it at 0.6. With 0.25 letting go of the ceiling pays once 6% of the landings succeed, with 0.6 only from 32% on. It is still dearer than waiting, which costs 0.2 there, so giving up never pays. |
| **70% of Ceiling's training episodes start further on**: climbing, rolling over, hanging from the ceiling, rolling back, coming down, or close to the goal. | As on Wall the manoeuvre has to be learnt backwards. The scripted pilot can still save at least 89% of the starts from every part (1,000 on each difficulty). |
| **Hole starts from the brain of Roll, not from that of Ceiling.** | The plan starts every level from the one before it. Ceiling was still training, and what it teaches, hanging from a ceiling, is not needed here. Roll's brain already flies through the widest hole in one drive in five. |
| **On Hole and Slot touching the wall costs 0.5 for every second** in which the body touches anything, and a hard touch (3 m/s) ends the drive as a crash. | The plan asks for a penalty and warns that a small one makes cars ram the hole. Half a second against the edge costs more than the hole pays. |
| **On Hole and Slot, too, 70% of the training episodes start further on**: on the way up, in the hole, behind the wall, or close to the goal. | As on the levels before. The scripted pilots can still save at least 86% of the starts from every part. |
| **Slot's slot is narrower than the car from the beginning**: 1.8 m wide on the easiest difficulty, 1.6 m on the hardest. Its height shrinks from 7 to 5 m. | A wide slot would first teach the car to fly through upright. That is of no use later, and a car that is tilted only a little is even wider than an upright one, so nothing leads from there to lying on its side. |
| **Slot's slot is 7 m up instead of 5.5 m**, also on the final course. | Lying on its side a car has no lift. The scripted pilot came out of the slot falling at 5 m/s with no height left to catch itself. |
| **On Slot up to 0.1 is paid for turning the roof to the side within 8 m of the slot**, and given back by whoever turns away again. | The plan asks for "roll alignment near the slot". More than that would make ramming the wall on its side worth more than hovering in front of it. |
| **On CarPark a car is parked only if all of it stands between the lines of the bay** (2.9 x 5.4 m), either way round, besides everything that "landed" asks for. The free bay on the final course has the same rule. | The task is to "land in the single free bay". Within 2 m of its middle, which is all that "landed" asks for, a car could stand half in the lane or lean on the next car. After Ceiling I looked for such gaps before training, not after it. |
| **CarPark's rows reach from edge to edge of the platform, and the first one is always full.** Harder means less room beside the free bay: at first it looks like three free bays, at the end there is 1 m to the cars on both sides. | The rows used to leave 2.6 m at both ends and had gaps on the easy difficulties. A car could have driven to the bay without flying over anything. |
| **CarPark starts from the brain of Wall, not from that of Slot.** | Measured before training: Wall's brain flies over the parked cars as over its wall and parks in 122 of 400 practice drives, and even in 20 of 400 from the usual starts. Slot's brain managed 0 of 400: it has never had anything beside it and drives backwards until it touches the row behind. |
| **On CarPark up to 0.1 is paid for pointing along the bay within 8 m of it**, and given back on leaving. A crash costs 0.35. | The plan asks for "aligned with the bay". At a price of 0.35 hovering above the bay is worth more than diving into the cars beside it. |
| **On Traffic overtaking counts only above the truck, at most 4.5 m above its roof**: a gate that rides on the truck and has to be passed before the ring counts. | The task is to "fly over a slow truck". Without the gate a quick car would overtake on the other lane before the bus comes. The gate is also the plan's "height in a band only": above it nothing is paid, and the distance to it grows. Following the truck earns nothing, because the gate drives on. |
| **On Traffic every car has a road, a truck and a bus of its own** in training and in tests, too far from the others for its rays. A crowd in the app shares one road, because there all cars start together. | On one road for all, the truck would be anywhere when a car starts. |
| **On Traffic all 15 seconds together cost 0.3**, not 0.5, and a crash 0.35. A second costs as much as on Hole, Slot and CarPark. | With 0.5 following the truck would cost more than ramming it. Then a crash would need a higher price, and on Roll a high price kept the cars from trying. |
| **On Traffic the traffic has been on its way for up to 1.5 s when a car starts**, and the ring lies 30 to 42 m down the road. | Otherwise truck and bus would be at the same place every time. The truck reaches the ring after 10.8 s at the earliest; the scripted pilot is done after 11.1 s on average and is never caught. |
| **70% of the training episodes on CarPark and Traffic start further on** along a good flight. | As on the levels before. The scripted pilots can still save at least 95% of the starts from every part. |
| **Zigzag and Loop** are not in the plan. They are trained and tested like the others, with the gate of 80%. | The plan's course has a ramp and a loop, but no level that teaches them. The zigzag is one of the obstacles that the owner asked for on top. |
| **The wheels drive on the surface of the loop; the body feels only a core 25 cm behind it.** On a good drive the nose never comes that close. | The physics engine looks for contacts ahead of a fast car. On a curved track it found some where there were none, and stopped cars on smooth track as if at a wall. A car that really falls onto the track is still stopped by the core. |
| **Round the loop there is a check at every eighth of the way**, each with 3 wheels on the track and the roof within 25 degrees of where it belongs. | With a check at every quarter a car could fly from one to the next. Now less than 2 m lie between where one still counts and where the next one does. |
| **Several goals of one kind share the pay**: openings to fly through, places to touch, directions to point in. | So the dense rewards never add up to more than the success bonus, however many goals a level has. On the levels trained before there is only one of each kind, so nothing changes for them. |
| **On Zigzag flying over the pillars does not count**: each row has to be passed below their tops. | Weaving through is the task. |
| **"Dense rewards never add up to more than success" is checked for earnings and for costs separately.** | Wall has two terms more than Drive. No episode can collect more than 0.8 on its way, or lose more than 0.8 by being slow. |

## The app

| Decision | Why |
|---|---|
| **The car that follows the mouse has the brain of Drive.** Its goal moves over the floor with the mouse, and only an accident ends the drive. | The plan asks for a car that chases the mouse. Drive is the level whose goal can lie anywhere. Its brain has never seen a goal move, but a test shows that it follows one all the same: 2.4 m behind at 2 m/s, 4.2 m at 4 m/s, without an accident in 60 s. |
| **Rays, inputs and outputs are shown for one car at a time**: the 24 rays in the scene, the 89 inputs and 8 outputs as bars. | The plan asks for that overlay. With a crowd nobody could tell whose rays they are. |

## The course

| Decision | Why |
|---|---|
| **The course has seven obstacles: zigzag, ramp and loop, wall, ceiling, hole, slot, car park, and no traffic.** The zigzag and the wall are more than the plan asks for. | The owner approved this layout on 2026-12-23, as drawn in [the plan of the course](course.md). They had asked for more obstacles. The traffic needs a long road of its own, and the plan's course has none either. |
| **On the course a car measures its place, its nose and its roof from the obstacle that comes next**, as if that stood in the small arena of the level that teaches it. The 89 inputs stay what they are. | In the axes of the whole course the same wall would look like a different one, and half of them stand the other way round. A test puts the same car before each obstacle on the course and on its small level and compares what it sees. |
| **Every obstacle is worth the same**: an equal share of the reward for progress and for checkpoints, and an equal share of the practice, however many goals it has. | Counted by goals, the loop with its seven checks would be worth seven walls. |
| **Practice on the course begins at a moment of a drive of the scripted pilot**, nudged to the side, turned, faster or slower. 6,799 such moments are kept in `configs/course_flights.csv` (`make course-flights`). | On the small levels a formula works out good starts. Here it would take one for each obstacle and for every way between two of them. Only where a drive begins comes from the pilot: the car is never shown what the pilot did next. Tests never begin there. |
| **Gamma is 0.998 on the course**, not the 0.995 of the plan. | A drive takes most of a minute. What comes 50 s later counts less than 2% with 0.995 and 19% with 0.998. |
| **The learning rate is 1e-4 on the course**, a third of the plan's. | It begins with a brain that knows everything already. With 3e-4 that brain forgot the traffic and half of the slots within 1.4M steps (`trial_d` in [experiments](experiments.md)). |
| **40% of the cars go on practising the ten small levels while the others train on the course.** | What is not practised gets lost: every level so far has shown it. |
| **In training, a drive in which nothing gets better for 10 s is cut off.** The trainer counts that as time run out, not as an end, so it changes no incentive. No test does it. | A car that stands still uses up 1500 steps, one that crashes 40. Behind the slot 94% of all steps came from cars that stood still. |
| **The course has one difficulty, and is tested on that alone**: 500 starts, not three times 500. | Its layout is the owner's, so nothing on it gets easier or harder. Testing the same thing three times would only look like more tests. |

## One brain for everything

| Decision | Why |
|---|---|
| **One brain is taught by the ten brains that passed the levels, before it trains on the course** (`make teach`). It drives on all levels, and in every situation it gets into, the brain that passed that level says what it would do there (DAgger, with several teachers). The plan knows only `--initialize-from`. | A chain of runs, each from the one before, forgets: Traffic's brain solves nothing but Traffic and a little of Drive. PPO on all the levels at once would have had to find out everything a second time. This took 25 minutes. |
| **The scripted pilots teach nothing.** All ten teachers have learnt by trial and error, and so everything the car does comes from there. | It is a project about reinforcement learning. A brain that copies a script would show that the script works. |
| **The taught brain's critic is taught as well**, on what really followed when it drove, on the levels and on the course. | PPO begins by trusting the critic. One that knows nothing would have spoilt the driver in the first minutes. |
| **The learning maths of PPO is untouched.** Teaching is a program of its own and only leaves a checkpoint, from which the usual trainer goes on. | `ppo_diag` has to stay the same as stock PPO. |
| **Several levels can be trained side by side in one app**, each with cars, reward weights and a difficulty of its own. Their arenas stand next to each other, too far apart for any ray to reach the next one. | Every new level wipes out most of what a brain could do before ([`retention_matrix`](../results/comparisons/retention_matrix.png)), and the course needs all of it. A test drives every level alone and then beside all the others: after a second of driving none of the 89 inputs differs by more than 0.00004. |
| **A scripted pilot measures its place from the middle of its own arena.** | Five of them took the middle of the world for it, which was the same thing as long as there was one arena. Trained brains were never affected: what they see was always measured from their arena. |

## Publishing

| Decision | Why |
|---|---|
| **The levels have plain names**, in five groups: drive, jump, fly, land, everything. | The plan numbered them. The owner asked for names that say what a level is for. |
| **A run from before the new names is still tested by the app it kept**, which is asked for the level by its old name (`known_as` in `paths.py`). | A newer app might judge differently. Four tests that were repeated this way gave the same numbers to the last byte. |
| **No trained brain is in the repository.** | The owner's wish: everyone trains their own. [The guide](training.md) has every command for it, and the way to the first brain was [tried in a fresh copy](experiments.md#afterwards-do-the-instructions-work). |
| **The project is under the [MIT License](../LICENSE).** | The owner's choice. One function of the trainer comes from ML-Agents and keeps its own licence, Apache 2.0. |
| **Results are published as pictures and films**, not as tables or PDF files. | The owner's wish as well. Every run writes its raw numbers, and each graph also as CSV and PDF, into `artifacts/` on the computer that made it. |
| **The repository begins with one commit.** | The 69 commits before it contained brains and raw data. What happened in them is in the [log of experiments](experiments.md) and on this page. |
| **Moving pictures in the docs are WebP, and films are downloads.** | GitHub shows WebP in a page, but does not play a film that is kept in a repository. |
