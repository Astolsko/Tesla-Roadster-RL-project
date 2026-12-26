using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>The whole environment as the trainer will use it: cars, ML-Agents, observations, episodes and rewards.</summary>
    public sealed class SimulationTests
    {
        const float Dt = 0.02f;
        Simulation simulation;
        RocketCarAgent template;

        [SetUp]
        public void Build()
        {
            Physics.simulationMode = SimulationMode.Script;
            template = RocketCarAgent.Build();
            simulation = new GameObject("Simulation").AddComponent<Simulation>();
            simulation.CarPrefab = template;
        }

        [TearDown]
        public void Clear()
        {
            simulation.Unload();
            UnityEngine.Object.DestroyImmediate(simulation.gameObject);
            UnityEngine.Object.DestroyImmediate(template.gameObject);
            Academy.Instance.Dispose();
            Physics.simulationMode = SimulationMode.FixedUpdate;
        }

        /// <summary>The file for one level, or the folder with all of them.</summary>
        static string RewardsOf(string level) => Path.Combine(Application.dataPath, "..", "..", "configs", "rewards", level == null ? "" : level + ".json");

        void Load(int cars, string level = "Drive", uint seed = 1, float difficulty = 1f, Func<RocketCarAgent, IDriver> driver = null, float practice = 0f, bool adapt = false, bool together = false, string rewards = "Drive")
        {
            simulation.Load(new EnvArgs
            {
                Level = level, Cars = cars, Seed = seed, Difficulty = difficulty, Practice = practice, Adapt = adapt,
                Rewards = RewardsOf(rewards),
            }, false, together);
            foreach (RocketCarAgent agent in simulation.Agents) agent.Driver = driver?.Invoke(agent);
        }

        void Run(float seconds, Action everyStep = null)
        {
            for (int i = 0; i < Mathf.RoundToInt(seconds / Dt); i++)
            {
                simulation.StepOnce(Dt);
                Physics.Simulate(Dt);
                everyStep?.Invoke();
            }
        }

        sealed class Script : IDriver
        {
            readonly Action<CarState, float[]> decide;
            public int Decisions;
            public Script(Action<CarState, float[]> decide) => this.decide = decide;
            public void Decide(in CarState state, float[] actions)
            {
                Decisions++;
                decide(state, actions);
            }
        }

        static Script Flailing(int seed)
        {
            var random = new System.Random(seed);
            return new Script((_, a) => { for (int i = 0; i < a.Length; i++) a[i] = (float)(2.4 * random.NextDouble() - 1.0); });
        }

        /// <summary>Random, but with enough lift to leave the ground cleanly and fly out of bounds.</summary>
        static Script Soaring(int seed)
        {
            var random = new System.Random(seed);
            return new Script((_, a) =>
            {
                for (int i = 0; i < a.Length; i++) a[i] = (float)(2.0 * random.NextDouble() - 1.0);
                for (int i = Act.FrontLeft; i <= Act.RearRight; i++) a[i] = 0.775f + 0.075f * a[i];
            });
        }

        [Test]
        public void ObservationsAre89FiniteNumbersBetweenMinusOneAndOne([ValueSource(typeof(Level), nameof(Level.Ids))] string level)
        {
            int slot = 0, checkedVectors = 0;
            // On the level Roll only a car that has been upside down sees where its roof belongs. Flailing ones never get that far.
            Load(16, level, driver: _ => Flailing(slot++), practice: level == LevelRoll.LevelId ? 0.5f : 0f);
            var low = Enumerable.Repeat(1f, 89).ToArray();
            var high = Enumerable.Repeat(-1f, 89).ToArray();
            int step = 0;
            Run(40f, () =>
            {
                if (step++ % 3 != 0) return;   // only right after a decision; ML-Agents clears them when an episode ends
                foreach (RocketCarAgent agent in simulation.Agents)
                {
                    IReadOnlyList<float> obs = agent.GetObservations();
                    Assert.AreEqual(89, obs.Count);
                    for (int i = 0; i < 89; i++)
                    {
                        if (!(obs[i] >= -1f && obs[i] <= 1f)) Assert.Fail($"observation {i} is {obs[i]}");   // also catches NaN
                        low[i] = Mathf.Min(low[i], obs[i]);
                        high[i] = Mathf.Max(high[i], obs[i]);
                    }
                    checkedVectors++;
                }
            });
            // Without traffic its slots stay at zero. Anything else that never changes is not wired up.
            for (int i = 0; i < 89; i++)
                if (level == LevelTraffic.LevelId || i is < Observations.ObstacleOffset or >= Observations.Rays)
                    Assert.Greater(high[i] - low[i], 0.01f, $"observation {i} never changed in {checkedVectors} samples");
                else
                    Assert.AreEqual((0f, 0f), (low[i], high[i]));
        }

        [Test]
        public void GoalIsSeenFromTheCar()
        {
            Load(1);
            Run(0.06f);
            RocketCarAgent agent = simulation.Lead;
            IReadOnlyList<float> obs = agent.GetObservations();
            Vector3 seen = new(obs[Observations.GoalOffset], obs[Observations.GoalOffset + 1], obs[Observations.GoalOffset + 2]);
            CarState s = agent.Car.State;
            Vector3 truth = s.ToLocal(agent.Episode.Goal.CarTarget - s.Position);
            Assert.Less(Vector3.Distance(Observations.Squash(truth), seen), 0.01f);
            Assert.AreEqual(1f, obs[Observations.GoalNormal + 1], 0.001f);
            Assert.AreEqual(1f, obs[Observations.WheelContact]);
        }

        /// <summary>
        /// On the course a brain has to recognise what it has learnt on the small levels: a car in front of an obstacle must see the same place, direction and goal
        /// as if it stood in front of it on the level that teaches it.
        /// </summary>
        [Test]
        public void OnTheCourseAnObstacleLooksLikeOnTheLevelThatTeachesIt()
        {
            float[] Seen(string level, Vector3 at, Quaternion turned, Goal goal, in Place place)
            {
                Load(1, level);
                RocketCarAgent agent = simulation.Lead;
                agent.Car.ResetTo(at, turned, turned * new Vector3(1f, 2f, 5f));
                Physics.SyncTransforms();
                var into = new float[Observations.Size];
                Observations.Write(into, agent.Car, agent.Arena, place, goal, goal.Normal, simulation.Rays, 0);
                return into;
            }
            Load(1, LevelCourse.LevelId);
            Goal[] goals = simulation.SampleEpisode(0, 0).Goals;
            var level = new LevelCourse();
            foreach ((string stage, string teacher) in new[] { ("Zigzag", "Zigzag"), ("Ramp", "Loop"), ("Loop", "Loop"), ("Hole", "Hole"), ("Slot", "Slot"), ("Parked", "CarPark") })
            {
                int first = Array.IndexOf(LevelCourse.Stages, stage);
                Place place = level.MeasuredFrom(first);
                Load(1, teacher);
                Goal small = simulation.SampleEpisode(0, 0).Goals[stage == "Loop" ? 1 : 0], big = goals[first].SeenFrom(place);
                Vector3 at = new(3f, 4f, -9f);
                Quaternion turned = Quaternion.Euler(10f, 30f, 20f);
                float[] there = Seen(teacher, at, turned, small, default), here = Seen(LevelCourse.LevelId, place.Outside(at), place.Turn * turned, goals[first], place);
                if (stage != "Ramp") Assert.Less(Vector3.Distance(small.Point, big.Point), 0.01f, $"{stage}: {small.Point} on {teacher}, {big.Point} here");       // on the small level the ramp stands further from the loop
                // The hole is a little wider here than on the small level, so the nearest way through it lies a little further aside.
                for (int i = 0; i < (stage == "Ramp" ? Observations.GoalOffset : Observations.Rays); i++) Assert.AreEqual(there[i], here[i], stage == "Hole" && i >= Observations.GoalOffset ? 0.015f : 2e-3f, $"{stage}, number {i}");
            }
            // The wall and the ceiling are driven the other way. Their goals are not at the same place as on the small levels, but the obstacles are.
            Vector3 gate = goals[Array.IndexOf(LevelCourse.Stages, "Wall")].SeenFrom(level.MeasuredFrom(Array.IndexOf(LevelCourse.Stages, "Wall"))).Point;
            Assert.AreEqual((0f, 0f), (gate.x, gate.z));
            Goal marker = goals[Array.IndexOf(LevelCourse.Stages, "Ceiling")];
            Vector3 mark = marker.SeenFrom(level.MeasuredFrom(Array.IndexOf(LevelCourse.Stages, "Ceiling"))).Point;
            Assert.IsTrue(Mathf.Abs(mark.x) <= 7f && mark.z is > -14f and < 8f && mark.y == LevelCeiling.Height, $"the marker must be where it can be on the small level, not at {mark}");
        }

        [Test]
        public void BeforeTheRollTheRoofHasNowhereToPoint()
        {
            Load(1, "Roll");
            Run(0.06f);
            Assert.AreEqual(new[] { 0f, 0f, 0f }, simulation.Lead.GetObservations().Skip(Observations.GoalNormal).Take(3).ToArray());
        }

        [Test]
        public void RaysSeeTheWorldButNotOtherCars()
        {
            Load(2, "Proving");
            Run(0.02f);
            int ahead = Array.FindIndex(SensorRays.Directions, d => Vector3.Angle(d, Vector3.forward) < 0.1f);
            int down = Array.FindIndex(SensorRays.Directions, d => Vector3.Angle(d, Vector3.down) < 0.1f);
            simulation.Agents[0].Car.ResetTo(new Vector3(0f, CarSpec.RestHeight, -30f), Quaternion.identity);
            simulation.Agents[1].Car.ResetTo(new Vector3(0f, CarSpec.RestHeight, -24f), Quaternion.identity);   // straight in front
            Physics.SyncTransforms();
            simulation.Rays.CastAll();
            Assert.IsTrue(simulation.Rays.Hit(0, ahead));
            Assert.AreEqual(19.5f, simulation.Rays.Distance(0, ahead), 0.01f);   // the wall, not the car
            Assert.AreEqual(CarSpec.RestHeight, simulation.Rays.Distance(0, down), 0.01f);
        }

        [Test]
        public void DecidesEveryThirdPhysicsStep()
        {
            var driver = new Script((_, a) => Act.Idle(a));
            Load(1, driver: _ => driver);
            Run(3f);
            Assert.AreEqual(50, driver.Decisions);
        }

        [Test]
        public void TrainerIsPaidExactlyWhatTheLedgerRecords()
        {
            int slot = 0, episodes = 0;
            var seen = new HashSet<Outcome>();
            Load(20, driver: _ => Flailing(slot++));
            foreach (RocketCarAgent agent in simulation.Agents)
                agent.Finished += a =>
                {
                    episodes++;
                    seen.Add(a.Episode.Outcome);
                    Assert.AreEqual(a.Episode.Rewards.Sum, a.GetCumulativeReward(), 1e-3f);
                };
            Run(60f);
            Assert.Greater(episodes, 40);
            TestContext.WriteLine($"MEASURED {episodes} episodes of random flailing ended in: {string.Join(", ", seen)}");
        }

        [Test]
        public void SameSeedRepeatsTheRunAndAnotherSeedDoesNot()
        {
            // A crash is not exactly repeatable (see CarPhysicsTests) and can end a step sooner or later, which shifts all of
            // that car's later decisions. So each car counts until its body first touches something.
            List<string> Record(uint seed)
            {
                var log = new List<string>();
                var episode = new Dictionary<RocketCarAgent, int>();
                Load(60, seed: seed);
                foreach (RocketCarAgent agent in simulation.Agents)
                {
                    int slot = episode.Count;
                    episode[agent] = 0;
                    agent.Driver = Soaring(slot);
                    agent.Finished += a =>
                    {
                        if (a.Car.BodyTouched) episode[a] = int.MinValue;
                        if (episode[a] < 0) return;
                        log.Add($"{a.name} episode {episode[a]}: {a.Episode.Outcome} {a.Episode.Elapsed:R} {a.Car.Body.position:R}");
                        a.Driver = Soaring(1000 * ++episode[a] + slot);
                    };
                }
                Run(20f);
                log.Sort();
                return log;
            }
            List<string> first = Record(5), second = Record(5), other = Record(6);
            TestContext.WriteLine($"MEASURED {first.Count} episodes repeated exactly");
            Assert.Greater(first.Count, 20);
            CollectionAssert.AreEqual(first, second);
            CollectionAssert.IsNotSubsetOf(other.Take(5), first);
        }


        /// <summary>
        /// A few practice starts are about to hit something. If the drive is over before the brain has been asked even once, ML-Agents does not tell
        /// Python about it, and an evaluation that counted it waited for ever.
        /// </summary>
        [Test]
        public void AnEpisodeThatIsOverBeforeTheFirstDecisionIsNotReported()
        {
            Load(1);
            RocketCarAgent agent = simulation.Lead;
            int finished = 0;
            agent.Finished += a =>
            {
                finished++;
                Assert.IsTrue(a.Asked);
                Assert.AreEqual(a.Episode.Rewards.Sum, a.GetCumulativeReward(), 1e-4f, "nothing left over from the drive that nobody heard of");
            };
            void HitTheFloor() => agent.Car.ResetTo(agent.Car.State.Position + 0.1f * Vector3.up, agent.Car.State.Rotation, 20f * Vector3.down);

            Run(3f * Dt);               // the brain is asked in the first step, and then in every third
            HitTheFloor();
            Run(2f * Dt);
            Assert.AreEqual((0, 1), (agent.Unasked, finished), "this one was asked. The next one has just begun");
            Assert.IsFalse(agent.Asked);
            HitTheFloor();
            Run(2f * Dt);
            Assert.AreEqual((1, 1), (agent.Unasked, finished), "over before it was asked");
            Assert.AreEqual((Outcome.Running, true), (agent.Episode.Outcome, agent.Asked), "and the next one has begun and is asked in the same step");
            HitTheFloor();
            Run(2f * Dt);
            Assert.AreEqual((1, 2), (agent.Unasked, finished));
        }

        /// <summary>
        /// Every level can be solved in time from its hardest starts, and in the way that is meant: the wall by jumping it, with a roll where one is asked for, the ceiling
        /// by sticking to it, the hole and the slot by flying through them, the traffic by flying over the truck.
        /// </summary>
        [Test]
        public void AScriptedPilotSolves([Values("Drive", "Zigzag", "Loop", "Wall", "Roll", "Ceiling", "Hole", "Slot", "CarPark", "Traffic", "Course")] string level)
        {
            const int cars = 50, perCar = 10, episodes = cars * perCar;
            int solved = 0, counted = 0;
            float time = 0f;
            var failures = new List<string>();
            var done = new Dictionary<RocketCarAgent, int>();
            Load(cars, level, seed: 77);
            var reached = new int[simulation.Lead.Episode.Stages + 1];
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                agent.Driver = Pilots.For(agent.Arena, agent.Episode);
                done[agent] = 0;
                agent.Finished += a =>
                {
                    if (done[a]++ >= perCar) return;   // a fixed number per car: quick episodes must not count more often
                    counted++;
                    reached[a.Episode.Stage]++;
                    if (a.Episode.Outcome == Outcome.Success) { solved++; time += a.Episode.Elapsed; }
                    else failures.Add($"{a.Episode.Outcome} at {a.Car.Body.position}, goal {a.Episode.Goal.Point}, {a.Episode.Elapsed:0.0} s, start {a.Episode.Facts.Start} "
                        + $"heading {a.Episode.Facts.StartHeading:0}, rolled {360f * a.Episode.Rolled:0}, goals reached {a.Episode.Stage}");
                };
            }
            for (int second = 0; second < (simulation.Arena.Level.TimeLimit + 1f) * perCar && counted < episodes; second++) Run(1f);

            (float low, float high) = Statistics.Wilson((float)solved / counted, counted);
            TestContext.WriteLine($"MEASURED scripted pilot on {level}, hardest starts: {solved}/{counted} solved, "
                + $"95% interval {100 * low:0.0} to {100 * high:0.0}%, {time / Mathf.Max(1, solved):0.0} s on average");
            foreach (string failure in failures) TestContext.WriteLine("  not solved: " + failure);
            if (reached.Length > 3) TestContext.WriteLine("  drives by the number of goals reached: " + string.Join(", ", reached.Select((n, goals) => $"{goals}: {n}")));
            Assert.AreEqual(episodes, counted);
            Assert.GreaterOrEqual(low, 0.95f, string.Join("\n", failures.Take(20)));
        }

        /// <summary>
        /// Not a check: make course-flights runs it after a change to the course, to the car or to the pilot. It writes down moments of drives that solve the course,
        /// from which practice on the course starts. See CourseFlights.
        /// </summary>
        [Test, Explicit]
        public void RecordCourseFlights()
        {
            const int cars = 12;
            Load(cars, LevelCourse.LevelId, seed: 91);
            var drives = simulation.Agents.ToDictionary(a => a, _ => new List<CourseFlights.Moment>());
            var rolled = new Dictionary<RocketCarAgent, float>();
            var before = new Dictionary<RocketCarAgent, CourseFlights.Moment>();        // a car is judged a step later: only then is it known which goals it had reached
            var kept = new List<CourseFlights.Moment>();
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                agent.Driver = Pilots.For(agent.Arena, agent.Episode);
                agent.Finished += a =>
                {
                    if (!drives.Remove(a, out List<CourseFlights.Moment> drive)) return;
                    Assert.AreEqual(Outcome.Success, a.Episode.Outcome);
                    // From behind the wall with the hole until it has caught its fall behind the slot, even the pilot has nothing to spare.
                    kept.AddRange(CourseFlights.Pick(drive, Dt, 0.6f, 15f, m => LevelCourse.Stages[m.Reached] == "Slot" || LevelCourse.Stages[m.Reached] == "Parked" && m.Position.z < 14f ? 0.35f : 1f));
                };
            }
            for (int second = 0; second < simulation.Arena.Level.TimeLimit && drives.Count > 0; second++)
                Run(1f, () =>
                {
                    foreach ((RocketCarAgent a, List<CourseFlights.Moment> drive) in drives)
                    {
                        CarState s = a.Car.State;
                        bool stands = s.WheelsTouching >= 3 && s.Up.y > 0.9f;
                        rolled[a] = stands ? 0f : rolled.GetValueOrDefault(a) + (s.WheelsTouching == 0 ? s.AngularVelocity.z * Dt : 0f);
                        float turned = Mathf.Abs(rolled[a]) < 0.15f ? 0f : rolled[a];          // tilting is not rolling over
                        if (before.TryGetValue(a, out CourseFlights.Moment m)) drive.Add(new CourseFlights.Moment(m.Position, m.Rotation, m.Velocity, m.Spin, a.Episode.Stage, m.Rolled, m.OnWheels));
                        before[a] = new CourseFlights.Moment(s.Position - a.Arena.Origin, s.Rotation, s.Velocity, s.AngularVelocity, 0, turned, s.WheelsTouching >= 3);
                    }
                });
            Assert.IsEmpty(drives);
            CourseFlights.Write(CourseFlights.File, kept);
            foreach (var part in kept.GroupBy(m => LevelCourse.Stages[m.Reached]))
                TestContext.WriteLine($"MEASURED {part.Key}: {part.Count()} moments, room for a nudge {part.Average(m => m.Room):0.00} on average, none at all for {100f * part.Count(m => m.Room == 0f) / part.Count():0}%");
        }

        /// <summary>
        /// Several levels at once: every car must see and do exactly what it would if its level were the only one, or it would learn something else than on
        /// the single levels. Each is paid by the weights of its own level.
        /// </summary>
        [Test]
        public void SeveralLevelsSideBySideAreTheSameAsEachOnItsOwn()
        {
            string[] levels = { "Drive", "Zigzag", "Wall", "Roll", "Loop", "Ceiling", "Hole", "Slot", "CarPark", "Traffic" };
            int cars = 2 * levels.Length;
            List<float[]>[] Drive(string level, Func<int, bool> watched)
            {
                Load(cars, level, seed: 12, rewards: null);
                foreach (RocketCarAgent agent in simulation.Agents) agent.Driver = Pilots.For(agent.Arena, agent.Episode);
                var seen = Enumerable.Range(0, cars).Select(_ => new List<float[]>()).ToArray();
                int step = 0;
                Run(1.2f, () =>
                {
                    if (step++ % 3 != 0) return;
                    foreach (RocketCarAgent agent in simulation.Agents)
                        if (watched(agent.Slot)) seen[agent.Slot].Add(agent.GetObservations().ToArray());
                });
                return seen;
            }
            List<float[]>[] together = Drive(string.Join(",", levels), _ => true);
            Assert.AreEqual(levels, simulation.Lessons.Select(l => l.Level.Id).ToArray());
            for (int slot = 0; slot < cars; slot++)
            {
                string level = levels[slot % levels.Length];
                Assert.AreEqual(level, simulation.ArenaOf(slot).Level.Id);
                Assert.AreEqual(RewardWeights.Parse(File.ReadAllText(RewardsOf(level))).ToString(), simulation.LessonOf(slot).Weights.ToString());
            }
            foreach (string level in levels)
            {
                int index = Array.IndexOf(levels, level);
                List<float[]>[] alone = Drive(level, slot => slot % levels.Length == index);
                float first = 0f, later = 0f;
                int rays = 0;
                for (int slot = index; slot < cars; slot += levels.Length)
                {
                    Assert.AreEqual((20, 20), (alone[slot].Count, together[slot].Count));
                    float Off(int decision, int input) => Mathf.Abs(alone[slot][decision][input] - together[slot][decision][input]);
                    bool IsRay(int input) => input is >= Observations.Rays and < Observations.Edges;
                    for (int input = 0; input < Observations.Size; input++)
                    {
                        first = Mathf.Max(first, Off(0, input));
                        if (!IsRay(input)) later = Mathf.Max(later, Off(19, input));
                        else if (Off(19, input) > 0.02f) { rays++; TestContext.WriteLine($"MEASURED ray input {input - Observations.Rays} of car {slot}: {alone[slot][19][input]} alone, {together[slot][19][input]} beside the others"); }
                    }
                }
                TestContext.WriteLine($"MEASURED {level} beside the others: observations differ by at most {first:0.00000} at the start, {later:0.00000} after 1.1 s, and {rays} ray inputs do");
                Assert.Less(first, 1e-3f, level);
                Assert.Less(later, 0.02f, level + ": rounding at a place further away may add up, but not to more");
                Assert.LessOrEqual(rays, 4, level + ": a ray that just grazes an edge may hit it or miss it");
            }
        }

        /// <summary>One level getting harder leaves the others as they are.</summary>
        [Test]
        public void EveryLevelHasItsOwnDifficulty()
        {
            Load(200, "Drive,Wall,Drive", seed: 13, difficulty: 0f, adapt: true, rewards: null);
            foreach (RocketCarAgent agent in simulation.Agents)
                if (agent.Arena.Level is LevelDrive) agent.Driver = new GoalDriver(agent.Arena, agent.Episode);
            Assert.AreEqual((133, 67), (simulation.Agents.Count(a => a.Arena.Level is LevelDrive), simulation.Agents.Count(a => a.Arena.Level is LevelWall)), "named twice, it gets twice as many cars");
            Run(25f);
            Assert.AreEqual(new[] { "Drive", "Wall" }, simulation.Lessons.Select(l => l.Level.Id).ToArray());
            Assert.Greater(simulation.Lessons[0].Difficulty, 0.05f);
            Assert.AreEqual(0f, simulation.Lessons[1].Difficulty);
        }

        /// <summary>However many goals there are on the way: together they pay what the weights promise and no more, so success stays the main thing.</summary>
        [Test]
        public void ManyGoalsOnTheWayShareWhatTheWeightsPromise([Values("Zigzag", "Loop", "Course")] string level)
        {
            RewardWeights w = RewardWeights.Parse(File.ReadAllText(RewardsOf(level)));
            var paid = new Dictionary<RewardTerm, List<float>>();
            foreach (RewardTerm term in new[] { RewardTerm.Progress, RewardTerm.Through, RewardTerm.Checkpoint, RewardTerm.Align, RewardTerm.Contact }) paid[term] = new List<float>();
            Load(50, level, seed: 31, rewards: level);
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                agent.Driver = Pilots.For(agent.Arena, agent.Episode);
                agent.Finished += a =>
                {
                    if (a.Episode.Outcome != Outcome.Success) return;
                    foreach ((RewardTerm term, List<float> sums) in paid) sums.Add(a.Episode.Rewards.Total(term));
                };
            }
            Run(level == LevelCourse.LevelId ? 75f : 20f);
            foreach ((RewardTerm term, List<float> sums) in paid)
            {
                TestContext.WriteLine($"MEASURED {level}, {term} in {sums.Count} solved drives: {sums.Min():0.000} to {sums.Max():0.000}, weight {w[term]:0.00}");
                Assert.Greater(sums.Count, 40);
                Assert.LessOrEqual(sums.Max(), w[term] + 1e-3f, term.ToString());
                // A goal on a surface counts from 2 m away, so the end of the way to it is not paid. And where the roof points right before the last goal is reached, less is left to earn.
                Assert.GreaterOrEqual(sums.Min(), term switch { RewardTerm.Align => 0.3f, RewardTerm.Progress => 0.75f, _ => 0.9f } * w[term], term.ToString());
            }
        }

        /// <summary>
        /// The physics engine used to stop cars on the loop as if they had driven into a wall, at every speed, where there was nothing but smooth track. A scrape
        /// is the first sign of that.
        /// </summary>
        [Test]
        public void NothingOnTheLoopStopsACarThatFollowsIt([Values(8f, 11f, 14f)] float speed)
        {
            var random = new Unity.Mathematics.Random(5u);
            int touched = 0, round = 0;
            const int cars = 60;
            Load(cars, "Loop", seed: 78);
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                EpisodeSetup setup = LevelLoop.BeforeTheLoop(ref random, LevelLoop.LoopX, LevelLoop.LoopZ, LevelLoop.LoopZ - 6f);
                setup.Goals = simulation.SampleEpisode(agent.Slot, 0).Goals;
                setup.Reached = 1;
                setup.Velocity = setup.Velocity.normalized * speed;
                agent.Driver = new LoopPilot(agent.Arena, agent.Episode) { IntoTheLoop = speed, RoundTheLoop = speed };
                agent.Episode.Begin(setup, agent.Car);
            }
            var past = new HashSet<RocketCarAgent>();
            Run(12f, () =>
            {
                foreach (RocketCarAgent agent in simulation.Agents)
                {
                    if (past.Contains(agent)) continue;
                    if (agent.Car.State.BodyTouching) touched++;
                    if (agent.Episode.Stage > Level.LoopChecks.Length) { past.Add(agent); round++; }
                }
            });
            TestContext.WriteLine($"MEASURED loop at {speed} m/s: {round} of {cars} cars got round, body touching in {touched} steps");
            Assert.AreEqual(cars, round);
            Assert.AreEqual(0, touched);
        }

        [Test]
        public void PracticeAddsShortEpisodesAndChangesNoOther()
        {
            EpisodeSetup[] Starts(float practice)
            {
                Load(20, practice: practice);
                return Enumerable.Range(0, 20).SelectMany(slot => Enumerable.Range(0, 100).Select(e => simulation.SampleEpisode(slot, (uint)e))).ToArray();
            }
            EpisodeSetup[] plain = Starts(0f), mixed = Starts(0.3f);
            Assert.AreEqual(0, plain.Count(s => s.Practice));
            Assert.AreEqual(0.3f, mixed.Count(s => s.Practice) / 2000f, 0.04f);
            for (int i = 0; i < plain.Length; i++)
                if (!mixed[i].Practice) Assert.AreEqual((plain[i].Position, plain[i].Rotation, plain[i].Goal.Point), (mixed[i].Position, mixed[i].Rotation, mixed[i].Goal.Point));
            Assert.Throws<ArgumentException>(() => Load(1, "Proving", practice: 0.3f), "only on levels that have practice starts");
        }

        /// <summary>Success must be easy to find in practice: whoever starts well inside the ring only has to brake, and no start ends in a crash by itself.</summary>
        [Test]
        public void BrakingIsEnoughToParkFromPracticeStartsInsideTheRing()
        {
            const int cars = 100, perCar = 3;
            int inside = 0, parkedInside = 0, parked = 0;
            var ends = new List<(Outcome outcome, float away)>();
            var done = new Dictionary<RocketCarAgent, int>();
            Load(cars, seed: 78, practice: 1f, driver: _ => new Script((s, a) =>
            {
                Act.Idle(a);
                a[Act.Throttle] = Mathf.Clamp(-0.6f * Vector3.Dot(s.Velocity, s.Forward), -1f, 1f);
            }));
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                done[agent] = 0;
                agent.Finished += a =>
                {
                    if (done[a]++ < perCar) ends.Add((a.Episode.Outcome, Vector3.Distance(a.Episode.Facts.Start, a.Episode.Facts.FinalGoal.CarTarget)));
                };
            }
            for (int second = 0; second < 21 * perCar && ends.Count < cars * perCar; second++) Run(1f);
            foreach ((Outcome outcome, float away) in ends)
            {
                if (outcome == Outcome.Success) parked++;
                if (away > 0.8f * Episode.GoalRadius) continue;
                inside++;
                if (outcome == Outcome.Success) parkedInside++;
            }
            TestContext.WriteLine($"MEASURED braking from practice starts: {parked}/{ends.Count} parked, {parkedInside}/{inside} of those well inside the ring; "
                + string.Join(", ", ends.GroupBy(e => e.outcome).Select(g => $"{g.Key} {g.Count()}")));
            Assert.AreEqual(cars * perCar, ends.Count);
            Assert.AreEqual(0, ends.Count(e => e.outcome is Outcome.Crash or Outcome.Fall or Outcome.Flipped));
            Assert.Greater(inside, 80);
            Assert.GreaterOrEqual(parkedInside, 0.95f * inside);    // a few slide out of the ring
        }

        /// <summary>A start in the middle of the roll is worth nothing to a learner if nobody can save it. The pilot goes on from wherever it is put.</summary>
        [Test]
        public void MostPracticeStartsOfTheRollCanStillBeSolved([Values(0f, 1f)] float difficulty)
        {
            const int cars = 250, perCar = 3;
            var ends = new List<(Outcome outcome, float given, float z)>();
            var done = new Dictionary<RocketCarAgent, int>();
            Load(cars, "Roll", seed: 81, difficulty: difficulty, practice: 1f);
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                agent.Driver = Pilots.For(agent.Arena, agent.Episode);
                done[agent] = 0;
                agent.Finished += a => { if (done[a]++ < perCar) ends.Add((a.Episode.Outcome, a.Episode.Given.Roll / Episode.FullTurn, a.Episode.Facts.Start.z)); };
            }
            for (int second = 0; second < 21 * perCar && ends.Count < cars * perCar; second++) Run(1f);
            Assert.AreEqual(cars * perCar, ends.Count);
            foreach ((string part, float from, float to) in new[] { ("on the climb", -1f, 1e-6f), ("in the first half of the roll", 1e-6f, 0.5f), ("in the second half", 0.5f, 0.999f), ("behind the wall, roll done", 0.999f, 2f) })
            {
                var some = ends.Where(e => e.given >= from && e.given < to).ToList();
                int solved = some.Count(e => e.outcome == Outcome.Success);
                TestContext.WriteLine($"MEASURED Roll, wall {LevelWall.WallHeight(difficulty)} m, scripted pilot from practice starts {part}: {solved} of {some.Count}, "
                    + string.Join(", ", some.GroupBy(e => e.outcome).Select(g => $"{g.Key} {g.Count()}")));
                Assert.Greater(solved, 0.8f * some.Count, part + ": what cannot be done teaches nothing");
            }
        }

        /// <summary>How the scripted pilot's drives from practice starts end, each with where it started and what that start had given the car.</summary>
        List<(Vector3 Start, int Stage, float Turned, Outcome Outcome, string End)> FromPracticeStarts(string level, uint seed, float difficulty)
        {
            const int cars = 250, perCar = 4;
            var ends = new List<(Vector3, int, float, Outcome, string)>();
            var done = new Dictionary<RocketCarAgent, int>();
            Load(cars, level, seed: seed, difficulty: difficulty, practice: 1f);
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                agent.Driver = Pilots.For(agent.Arena, agent.Episode);
                done[agent] = 0;
                agent.Finished += a =>
                {
                    if (done[a]++ < perCar) ends.Add((a.Episode.Facts.Start, a.Episode.Given.Stage, a.Episode.Given.Roll / Episode.FullTurn, a.Episode.Outcome,
                        $"{a.Episode.Outcome} at {a.Car.Body.position} after {a.Episode.Elapsed:0.0} s and {a.Episode.Stage} goals"));
                };
            }
            for (int second = 0; second < (simulation.Arena.Level.TimeLimit + 1f) * perCar && ends.Count < cars * perCar; second++) Run(1f);
            Assert.AreEqual(cars * perCar, ends.Count);
            return ends;
        }

        static void MostAreSolved(string level, float difficulty, string part, IEnumerable<Outcome> outcomes)
        {
            Outcome[] ends = outcomes.ToArray();
            int solved = ends.Count(o => o == Outcome.Success);
            TestContext.WriteLine($"MEASURED {level}, difficulty {difficulty}, scripted pilot from practice starts {part}: {solved} of {ends.Length}, "
                + string.Join(", ", ends.GroupBy(o => o).Select(g => $"{g.Key} {g.Count()}")));
            Assert.Greater(ends.Length, 40, part);
            Assert.Greater(solved, 0.8f * ends.Length, part + ": what cannot be done teaches nothing");
        }

        /// <summary>The same for the ceiling, from the climb to the ring, by the goals reached at the start and the share of a full turn that the car had rolled over.</summary>
        [Test]
        public void MostPracticeStartsAtTheCeilingCanStillBeSolved([Values(0f, 1f)] float difficulty)
        {
            var ends = FromPracticeStarts("Ceiling", 82, difficulty);
            const float half = 0.5f, bit = 1e-3f;
            foreach ((string part, int stage, float from, float to) in new[]
                     {
                         ("climbing", 0, -1f, bit), ("rolling over on the way up", 0, bit, half - bit), ("on the ceiling before the marker", 0, half - bit, half + bit),
                         ("on the ceiling at the marker", 1, half - bit, half + bit), ("rolling back", 1, half + bit, 1f - bit), ("upright again", 1, 1f - bit, 2f), ("close to the goal", 1, -1f, bit),
                     })
                MostAreSolved("Ceiling", difficulty, part, ends.Where(e => e.Stage == stage && e.Turned >= from && e.Turned < to).Select(e => e.Outcome));
        }

        /// <summary>And for the hole, from the climb through the hole to the ring.</summary>
        [Test]
        public void MostPracticeStartsAtTheHoleCanStillBeSolved([Values(0f, 1f)] float difficulty)
        {
            var ends = FromPracticeStarts("Hole", 83, difficulty);
            foreach ((string part, float from, float to) in new[] { ("climbing", -99f, -5f), ("before the hole", -5f, -2.5f), ("in the hole", -2.5f, 3f), ("behind the wall", 3f, 99f) })
                MostAreSolved("Hole", difficulty, part, ends.Where(e => e.Start.z >= from && e.Start.z < to).Select(e => e.Outcome));
        }

        /// <summary>And for the slot, by how far the car has turned on its side: from the run at the wall through the slot to the ring.</summary>
        [Test]
        public void MostPracticeStartsAtTheSlotCanStillBeSolved([Values(0f, 1f)] float difficulty)
        {
            var ends = FromPracticeStarts("Slot", 84, difficulty);
            foreach ((string part, float from, float to) in new[]
                     { ("on the run", -99f, -7.5f), ("lying down", -7.5f, -2.75f), ("in the slot", -2.75f, 2.75f), ("getting up", 2.75f, 7f), ("behind the wall", 7f, 99f) })
                MostAreSolved("Slot", difficulty, part, ends.Where(e => e.Start.z >= from && e.Start.z < to).Select(e => e.Outcome));
        }

        /// <summary>And for the car park, by how high above the free bay or how far before it.</summary>
        [Test]
        public void MostPracticeStartsAboveTheCarParkCanStillBeSolved([Values(0f, 1f)] float difficulty)
        {
            var ends = FromPracticeStarts("CarPark", 85, difficulty);
            float bay = LevelCarPark.Rows[LevelCarPark.FreeRow];
            foreach ((string part, float from, float to, float low, float high) in new[]
                     { ("climbing", -99f, bay - 9f, 0f, 9f), ("over the row in front", bay - 9f, bay - 2.5f, 0f, 9f), ("above the bay", bay - 2.5f, 99f, 1.5f, 9f), ("in the bay", bay - 2.5f, 99f, 0f, 1.5f) })
                MostAreSolved("CarPark", difficulty, part, ends.Where(e => e.Start.z >= from && e.Start.z < to && e.Start.y - CarSpec.RestHeight >= low && e.Start.y - CarSpec.RestHeight < high).Select(e => e.Outcome));
        }

        /// <summary>And for the pillars, by the rows it still has to pass, and for the loop: before it, on it and behind it.</summary>
        [Test]
        public void MostPracticeStartsAmongPillarsAndInTheLoopCanStillBeSolved([Values(0f, 1f)] float difficulty)
        {
            var ends = FromPracticeStarts("Zigzag", 87, difficulty);
            for (int row = 0; row <= LevelZigzag.Rows; row++) MostAreSolved("Zigzag", difficulty, $"past {row} rows", ends.Where(e => e.Stage == row).Select(e => e.Outcome));
            ends = FromPracticeStarts("Loop", 88, difficulty);
            for (int check = 0; check <= Level.LoopChecks.Length; check++) MostAreSolved("Loop", difficulty, $"with {check} checks of the loop behind it", ends.Where(e => e.Stage == check + 1).Select(e => e.Outcome));
        }

        /// <summary>And for the traffic: behind the truck, above it and in front of it.</summary>
        [Test]
        public void MostPracticeStartsInTrafficCanStillBeSolved([Values(0f, 1f)] float difficulty)
        {
            var ends = FromPracticeStarts("Traffic", 86, difficulty);
            foreach ((string part, int stage, float low, float high) in new[] { ("behind the truck", 0, 0f, LevelTraffic.Roof), ("high enough", 0, LevelTraffic.Roof, 9f), ("past its middle", 1, LevelTraffic.Roof, 9f), ("on the way down", 1, 0f, LevelTraffic.Roof) })
                MostAreSolved("Traffic", difficulty, part, ends.Where(e => e.Stage == stage && e.Start.y >= low && e.Start.y < high).Select(e => e.Outcome));
        }

        /// <summary>And for the course, by the obstacle that comes next.</summary>
        [Test]
        public void MostPracticeStartsOnTheCourseCanStillBeSolved()
        {
            var ends = FromPracticeStarts(LevelCourse.LevelId, 89, 1f);
            foreach (var e in ends.Where(e => e.Outcome != Outcome.Success).OrderBy(e => e.Stage)) TestContext.WriteLine($"  not solved: from {e.Start} with {e.Stage} goals, turned over {e.Turned:0.00}: {e.End}");
            foreach ((string name, _) in LevelCourse.Obstacles) MostAreSolved(LevelCourse.LevelId, 1f, $"with the {name} next", ends.Where(e => LevelCourse.Stages[e.Stage] == name).Select(e => e.Outcome));
        }

        /// <summary>
        /// The condition for learning the wall jump. A new brain answers with noise around 0, and such a car never leaves the ground. From practice
        /// starts it has to get over the wall and to park now and then, or no reward could teach it either.
        /// </summary>
        [Test]
        public void LuckGetsOverTheWallOnlyFromPracticeStarts([Values(0f, 1f)] float practice)
        {
            const int cars = 250, perCar = 2;
            var random = new System.Random(3);
            var ends = new List<(Outcome outcome, float z, bool past)>();
            var done = new Dictionary<RocketCarAgent, int>();
            float Noise() => Mathf.Clamp((float)(Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble())), -3f, 3f) / 3f;
            Load(cars, "Wall", seed: 79, difficulty: 0f, practice: practice, driver: _ => new Script((_, a) => { for (int i = 0; i < a.Length; i++) a[i] = Noise(); }));
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                done[agent] = 0;
                agent.Finished += a =>
                {
                    if (done[a]++ < perCar) ends.Add((a.Episode.Outcome, a.Episode.Facts.Start.z, a.Episode.PastWall));
                };
            }
            for (int second = 0; second < 21 * perCar && ends.Count < cars * perCar; second++) Run(1f);
            string Share(IEnumerable<(Outcome outcome, float z, bool past)> some)
            {
                var list = some.ToList();
                return $"{list.Count(e => e.past)} of {list.Count} get past the wall, {list.Count(e => e.outcome == Outcome.Success)} park, "
                    + string.Join(", ", list.GroupBy(e => e.outcome).Select(g => $"{g.Key} {g.Count()}"));
            }
            TestContext.WriteLine($"MEASURED luck at the wall, {(practice > 0f ? "practice" : "usual")} starts: {Share(ends)}");
            foreach ((float from, float to) in new[] { (-30f, -9f), (-9f, -5f), (-5f, -1f), (-1f, 3f), (3f, 12f), (12f, 30f) })
                TestContext.WriteLine($"  from z {from} to {to}: {Share(ends.Where(e => e.z >= from && e.z < to))}");
            Assert.AreEqual(cars * perCar, ends.Count);
            var before = ends.Where(e => e.z < 0f).ToList();
            if (practice == 0f) Assert.AreEqual(0, ends.Count(e => e.past), "if luck can do it, practice is not needed");
            else
            {
                Assert.Greater(before.Count(e => e.past), 0.05f * before.Count, "of those that start before the wall");
                Assert.Greater(ends.Count(e => e.outcome == Outcome.Success), 0.02f * ends.Count);
            }
        }

        [Test]
        public void PracticeSaysNothingAboutTheDifficulty([Values(0f, 1f)] float practice)
        {
            // Full throttle never parks. Counted, 200 failures make the level easier.
            int ended = 0;
            Load(100, difficulty: 0.5f, practice: practice, adapt: true, driver: _ => new Script((_, a) => { Act.Idle(a); a[Act.Throttle] = 1f; }));
            foreach (RocketCarAgent agent in simulation.Agents) agent.Finished += _ => ended++;
            for (int second = 0; second < 60 && ended < 300; second++) Run(1f);
            Assert.GreaterOrEqual(ended, 300);
            if (practice == 0f) Assert.Less(simulation.Difficulty, 0.45f);
            else Assert.AreEqual(0.5f, simulation.Difficulty);
        }

        /// <summary>The demonstrations in the app run through ML-Agents, unlike the headless ones.</summary>
        [Test]
        public void ScriptedPilotsAlsoPassInsideTheApp([Values("hover", "wall", "roll", "ceiling")] string id)
        {
            Load(1, "Proving");
            Run(0.1f);
            simulation.Watch(id, 1);
            for (int i = 0; i < 25 && !simulation.Watching.Finished; i++) Run(1f);
            Assert.IsTrue(simulation.Watching.Passed, simulation.Watching.Failure);
            simulation.StopWatching(null);
            Run(0.1f);
            Assert.AreEqual(Outcome.Running, simulation.Lead.Episode.Outcome);
        }

        /// <summary>What the app does when the car follows the mouse: the brain of the first level, which was only ever trained on goals that stay where they are.</summary>
        [Test]
        public void ATrainedCarFollowsAGoalThatMoves([Values(0f, 2f, 4f)] float speed)
        {
            if (!File.Exists(Path.Combine(Application.streamingAssetsPath, "brains", "Drive", "brains.json"))) Assert.Ignore("no brains yet: make showcase puts them into the app");
            using var library = new BrainLibrary("Drive");
            Load(1);
            simulation.Brain = library.Brain;
            RocketCarAgent car = simulation.Lead;
            car.Episode.Endless = true;
            int over = 0;
            car.Finished += _ => over++;
            const float radius = 14f, warmUp = 8f, seconds = 60f;
            float time = 0f, sum = 0f;
            Run(warmUp + seconds, () =>
            {
                time += Dt;
                float angle = speed / radius * time;
                var goal = new Vector3(radius * Mathf.Sin(angle), 0f, radius * Mathf.Cos(angle));
                car.Episode.MoveGoal(goal);
                if (time < warmUp) return;
                sum += Vector3.Distance(goal, Vector3.ProjectOnPlane(car.Car.Body.position, Vector3.up)) * Dt;
            });
            Debug.Log($"FOLLOWS speed={speed} mean distance={sum / seconds:0.00} m, accidents={over}");
            Assert.That(over, Is.Zero, "an endless drive ends only with an accident, and it should have none");
            Assert.That(sum / seconds, Is.LessThan(2f + speed), "it may be about a second behind");
        }

        [Test]
        public void ACrowdStartsTogetherSharesItsGoalsAndWaitsForTheLastCar()
        {
            int slot = 0;
            Load(30, "Wall", driver: _ => Soaring(slot++), together: true);
            simulation.Rests = _ => true;
            var ended = new List<RocketCarAgent>();
            foreach (RocketCarAgent agent in simulation.Agents) agent.Finished += a => ended.Add(a);
            for (int wave = 0; wave < 2; wave++)
            {
                simulation.StartWave();
                ended.Clear();
                Vector3 goal = simulation.Lead.Episode.Goal.Point;
                foreach (RocketCarAgent agent in simulation.Agents)
                {
                    Assert.AreEqual((goal, 0f, false), (agent.Episode.Goal.Point, agent.Episode.Elapsed, agent.Resting));
                    Assert.AreEqual(4, agent.Car.WheelsTouching);
                }
                Assert.Greater(simulation.Agents.Select(a => a.Car.Body.position).Distinct().Count(), 25, "but not from the same place");
                Run(21f);
                Assert.IsTrue(simulation.Agents.All(a => a.Resting));
                Assert.AreEqual(30, ended.Count, "one episode each");
                Vector3[] still = simulation.Agents.Select(a => a.Car.Body.position).ToArray();
                Run(1f);
                CollectionAssert.AreEqual(still, simulation.Agents.Select(a => a.Car.Body.position).ToArray());
            }
        }

        /// <summary>With one road for all, the truck would be anywhere when a car starts.</summary>
        [Test]
        public void InTrafficEveryCarHasARoadOfItsOwn()
        {
            int slot = 0;
            Load(9, "Traffic", driver: _ => Flailing(slot++), practice: 0.5f);
            Assert.AreEqual(9, simulation.Agents.Select(a => a.Arena).Distinct().Count());
            foreach (RocketCarAgent a in simulation.Agents)
                foreach (RocketCarAgent b in simulation.Agents)
                {
                    Vector3 between = a.Arena.Origin - b.Arena.Origin;
                    if (a != b) Assert.IsTrue(Mathf.Abs(between.x) > 60f || Mathf.Abs(between.z) > 150f, "too close: a car could see the other road");
                }
            int checkedStarts = 0;
            Run(40f, () =>
            {
                foreach (RocketCarAgent agent in simulation.Agents)
                {
                    if (agent.Episode.Elapsed > 0.021f || agent.Episode.Outcome != Outcome.Running) continue;
                    // What was given at the start, and at most one step more
                    EpisodeSetup last = simulation.SampleEpisode(agent.Slot, agent.Episodes - 1);
                    Vector3 truck = agent.Arena.VehicleAt(LevelTraffic.Truck) - agent.Arena.Origin, wanted = agent.Arena.Level.TrafficAt(agent.Arena.Level.Vehicles(1f)[0], last.TrafficTime);
                    Assert.AreEqual(wanted.z, truck.z, 0.1f);
                    if (last.Reached == 0) Assert.AreEqual(truck.z, agent.Episode.Goal.Point.z - agent.Arena.Origin.z, 0.1f, "the gate rides on the truck");
                    Vector3 from = agent.Episode.Facts.Start - agent.Arena.Origin;
                    Assert.Less(Vector3.Distance(last.Position, from), 1e-3f);
                    checkedStarts++;
                }
            });
            Assert.Greater(checkedStarts, 30);
        }

        [Test]
        public void ACrowdInTrafficSharesOneRoad()
        {
            Load(12, "Traffic", together: true);
            simulation.StartWave();
            Assert.AreEqual(1, simulation.Agents.Select(a => a.Arena).Distinct().Count());
            Vector3 gate = simulation.Lead.Episode.Goal.Point, truck = simulation.Arena.VehicleAt(LevelTraffic.Truck);
            Assert.IsTrue(simulation.Agents.All(a => a.Episode.Goal.Point == gate && a.Episode.Elapsed == 0f));
            Assert.AreEqual((truck.x, truck.z), (gate.x, gate.z));
            Run(2f);
            Assert.AreEqual(8f, simulation.Lead.Episode.Goal.Point.z - gate.z, 0.1f, "4 m/s for two seconds");
        }

        [Test]
        public void EvaluationAndTrainingNeverShareAStart()
        {
            EpisodeSetup[] Starts(uint seed)
            {
                Load(20, seed: seed);
                return Enumerable.Range(0, 20).SelectMany(slot => Enumerable.Range(0, 250).Select(e => simulation.SampleEpisode(slot, (uint)e))).ToArray();
            }
            var training = Starts(1).Concat(Starts(2)).Concat(Starts(1_999_999_999)).Select(s => s.Position).ToHashSet();
            EpisodeSetup[] evaluation = Starts(EnvArgs.FirstEvaluationSeed), again = Starts(EnvArgs.FirstEvaluationSeed);
            Assert.AreEqual(0, evaluation.Count(s => training.Contains(s.Position)));
            CollectionAssert.AreEqual(evaluation.Select(s => s.Position), again.Select(s => s.Position));
            Assert.Greater(evaluation.Select(s => s.Position).Distinct().Count(), 4990);
        }

        [Test]
        public void SwitchingLevelsLeavesNothingBehind()
        {
            Load(3);
            Run(1f);
            Load(2, "Proving");
            Run(1f);
            Load(3);
            foreach (RocketCarAgent agent in simulation.Agents)
            {
                Assert.AreEqual(4, agent.Car.WheelsTouching, "a car must be at its start as soon as the level is loaded");
                Assert.Less(Vector3.Distance(agent.transform.position, agent.Car.Body.position), 1e-4f);
            }
            Run(1f);
            foreach (RocketCarAgent agent in simulation.Agents) Assert.AreEqual(1f, agent.Episode.Elapsed, 0.05f);
            Assert.AreEqual(3, UnityEngine.Object.FindObjectsByType<RocketCarAgent>(FindObjectsSortMode.None).Length);
        }
    }
}
