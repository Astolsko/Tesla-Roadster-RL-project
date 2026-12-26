using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL.Tests
{
    /// <summary>Rewards, the definition of landed, how episodes start, and the command line.</summary>
    public sealed class RulesTests
    {
        static string RewardFolder => Path.Combine(Application.dataPath, "..", "..", "configs", "rewards");

        [Test]
        public void EveryLevelHasAKeyOfItsOwn()
        {
            Assert.AreEqual(Level.Ids.Length, PlaySession.LevelKeys.Length);
            Assert.AreEqual(Level.Ids.Length, PlaySession.LevelKeys.Distinct().Count());
            foreach (char key in PlaySession.LevelKeys)
                Assert.AreEqual(key switch { '-' => KeyCode.Minus, '=' => KeyCode.Equals, _ => KeyCode.Alpha0 + (key - '0') }, (KeyCode)key);
            Assert.AreEqual("Course", Level.Ids[PlaySession.LevelKeys.IndexOf('0')], "as docs/course.md says");
        }

        [Test]
        public void TheDocsNameTheRightKeyForTheirLevel()
        {
            string pages = Path.Combine(Application.dataPath, "..", "..", "docs", "levels");
            foreach (string id in Level.Ids.Where(id => id != ProvingGround.LevelId))
            {
                string page = Path.Combine(pages, (id == LevelCarPark.LevelId ? "car-park" : id.ToLowerInvariant()) + ".md");
                StringAssert.Contains($"press **{PlaySession.LevelKeys[Array.IndexOf(Level.Ids, id)]}** for ", File.ReadAllText(page), id);
            }
        }

        // ---- rewards

        static RewardWeights WeightsOf(string level) => RewardWeights.Parse(File.ReadAllText(Path.Combine(RewardFolder, level + ".json")));

        /// <summary>Neither what a car can earn on its way nor what it can lose by being slow may ever add up to more than success pays.</summary>
        [Test]
        public void EveryRewardFileKeepsDenseRewardsBelowTheSuccessBonus()
        {
            string[] files = Directory.GetFiles(RewardFolder, "*.json");
            Assert.IsNotEmpty(files);
            foreach (string file in files)
            {
                RewardWeights w = RewardWeights.Parse(File.ReadAllText(file));
                RewardTerm[] earned = { RewardTerm.Progress, RewardTerm.Landing, RewardTerm.Height, RewardTerm.Roll, RewardTerm.Align, RewardTerm.Contact, RewardTerm.Through, RewardTerm.Checkpoint }, lost = { RewardTerm.Time, RewardTerm.StartSide };
                foreach (RewardTerm term in earned) Assert.GreaterOrEqual(w[term], 0f, $"{term} in {file}");
                foreach (RewardTerm term in lost) Assert.LessOrEqual(w[term], 0f, $"{term} in {file}");
                Assert.LessOrEqual(earned.Sum(t => w[t]), w[RewardTerm.Success], file);
                Assert.LessOrEqual(-lost.Sum(t => w[t]), w[RewardTerm.Success], file);
                Assert.Greater(w[RewardTerm.Success], 0f, file);
                Assert.LessOrEqual(w[RewardTerm.Centre], 0.5f * w[RewardTerm.Success], "arriving must count for more than arriving neatly: " + file);
                Assert.AreEqual(0f, w[RewardTerm.Approach], "it can be cheated and is only for an experiment: " + file);
            }
        }

        /// <summary>
        /// When a crash cost only 0.2, the first training learnt to dive at the goal and crash there: that was cheaper than
        /// staying alive next to it until the time ran out.
        /// </summary>
        [Test]
        public void CrashingAtTheGoalIsWorseThanWaitingThereAndBetterThanNotTrying()
        {
            RewardWeights w = WeightsOf("Drive");
            Assert.AreEqual(1f, w[RewardTerm.Success]);
            Assert.LessOrEqual(w[RewardTerm.Progress] - w[RewardTerm.Time] + w[RewardTerm.Landing], 1f, "even both together stay below success");
            Assert.AreEqual(-1f, w[RewardTerm.Fall]);
            Assert.AreEqual(-0.5f, w[RewardTerm.Time]);
            Assert.AreEqual(-0.5f, w[RewardTerm.Flipped]);
            Assert.Less(w[RewardTerm.Crash], w[RewardTerm.Time], "or it pays to dive at the goal");
            Assert.Greater(w[RewardTerm.Crash] + w[RewardTerm.Progress], w[RewardTerm.Time], "or it pays never to set off");
            Assert.Greater(w[RewardTerm.Crash], w[RewardTerm.Fall]);
        }

        const float Gamma = 0.995f, Decision = 0.06f;      // s between decisions

        /// <summary>What a reward is worth that comes so many seconds later.</summary>
        static float After(float seconds) => Mathf.Pow(Gamma, seconds / Decision);

        /// <summary>What something is worth that would add up to this over a whole episode and goes on for so many seconds.</summary>
        static float Slowly(float perEpisode, float seconds, float limit) => perEpisode * Decision / limit * (1f - After(seconds)) / (1f - Gamma);

        /// <summary>
        /// The ladder of the wall: every step on the way must be worth more than staying where the car is, and giving up must be worth least. Later
        /// rewards count less, as the trainer counts them: a decision takes 0.06 s and gamma is 0.995, so what comes 8 s later counts half.
        /// Without that cars park at the wall and never try. On the first level they dived at the goal when that was cheaper than waiting.
        /// </summary>
        [Test]
        public void AtTheWallEveryStepIsBetterThanWaitingAndGivingUpIsWorse([Values("Wall", "Roll")] string level)
        {
            RewardWeights w = WeightsOf(level);
            float Costs(float perEpisode, float seconds) => Slowly(perEpisode, seconds, new LevelWall().TimeLimit);
            float here = w[RewardTerm.Time] + w[RewardTerm.StartSide], there = w[RewardTerm.Time];

            // From standing in front of the wall. Running out of time is not an end for the trainer, so waiting goes on for ever.
            float waiting = Costs(here, 1e6f);
            float crashing = w[RewardTerm.Crash], tipping = After(2f) * w[RewardTerm.Flipped] + Costs(here, 2f);
            float climbing = After(1.5f) * w[RewardTerm.Height], hopping = climbing + waiting, failing = climbing * 0.8f + After(2f) * crashing + Costs(here, 2f);
            float over = climbing + Costs(here, 2f) + After(2f) * Costs(there, 1e6f);
            float parking = climbing + Costs(here, 2f) + After(2f) * Costs(there, 6f) + After(8f) * w[RewardTerm.Success];
            TestContext.WriteLine($"MEASURED {level}, from the wall on: park {parking:0.00}, get over and wait {over:0.00}, climb and come down again {hopping:0.00}, "
                + $"climb to the top and crash {failing:0.00}, wait {waiting:0.00}, tip over {tipping:0.00}, crash {crashing:0.00}, fall {w[RewardTerm.Fall]:0.00}, go round {w[RewardTerm.Around]:0.00}");
            Assert.Greater(parking, over + 0.3f);
            Assert.Greater(over, hopping);
            Assert.Greater(hopping, failing, "it pays to come down softly");
            Assert.Greater(failing, waiting, "an attempt that fails must still beat not trying");
            Assert.Greater(waiting, Mathf.Max(crashing, tipping), "or it pays to give up");
            Assert.Greater(crashing, Mathf.Max(w[RewardTerm.Fall], w[RewardTerm.Around]));
        }

        /// <summary>
        /// The roll, from the top of the flight over the wall, where the car could also just come down without one. While it is learning, most rolls end
        /// in a crash. If they had to succeed often before they paid, no car would dare to roll.
        /// </summary>
        [Test]
        public void ItPaysToRollLongBeforeMostRollsSucceed()
        {
            RewardWeights w = WeightsOf("Roll");
            float Time(float seconds) => Slowly(w[RewardTerm.Time], seconds, new LevelRoll().TimeLimit);

            float plain = Time(1e6f);     // lands without a roll, parks, and that is not enough
            float clean = After(1.7f) * w[RewardTerm.Roll] + Time(7.5f) + After(7.5f) * w[RewardTerm.Success], crash = After(1.2f) * w[RewardTerm.Crash] + Time(1.2f);
            float enough = (plain - crash) / (clean - crash);
            TestContext.WriteLine($"MEASURED Roll, from above the wall on: roll, land and park {clean:0.00}, no roll {plain:0.00}, roll and crash {crash:0.00}; "
                + $"rolling pays once {100f * enough:0}% of the rolls succeed");
            Assert.Less(enough, 0.25f);
            Assert.Less(crash, plain - 0.1f, "but a crash must still hurt");
        }

        /// <summary>
        /// The ladder of the ceiling, from take-off below it. Cars that stick to a ceiling can drive off its edge, so hanging there must
        /// not be the end of the road either: letting go has to pay long before most landings succeed.
        /// </summary>
        [Test]
        public void AtTheCeilingEveryStepIsBetterThanStayingAndGivingUpIsWorse()
        {
            RewardWeights w = WeightsOf("Ceiling");
            float Time(float seconds) => Slowly(w[RewardTerm.Time], seconds, new LevelCeiling().TimeLimit);
            const float forEver = 1e6f, arrives = 2f, touches = 3.5f, crashes = 4.5f, down = 8f, parked = 11f;     // s after take-off

            float up = After(arrives) * (w[RewardTerm.Align] + w[RewardTerm.Contact] + 0.35f * w[RewardTerm.Progress]), touched = up + After(touches) * 0.15f * w[RewardTerm.Progress];
            float waiting = Time(forEver), missing = After(arrives) * w[RewardTerm.Crash] + Time(arrives);
            float hanging = up + Time(forEver), staying = touched + Time(forEver), crashing = touched + After(crashes) * w[RewardTerm.Crash] + Time(crashes);
            float parking = touched + After(down) * 0.5f * w[RewardTerm.Progress] + Time(parked) + After(parked) * w[RewardTerm.Success];
            float letGo = (staying - crashing) / (parking - crashing), takeOff = (waiting - missing) / (parking - missing);
            TestContext.WriteLine($"MEASURED Ceiling, from take-off on: park {parking:0.00}, stay at the marker {staying:0.00}, hang before it {hanging:0.00}, let go and crash {crashing:0.00}, "
                + $"wait on the floor {waiting:0.00}, miss the ceiling and crash {missing:0.00}; letting go pays once {100f * letGo:0}% of the landings succeed, taking off once {100f * takeOff:0}% of the flights do");
            Assert.Greater(parking, staying + 0.3f);
            Assert.Greater(staying, hanging);
            Assert.Greater(hanging, waiting + 0.3f);
            Assert.Less(letGo, 0.1f, "on the level Roll the car did not dare to roll as long as that paid only from 20% success on");
            Assert.Less(takeOff, 0.1f);
            Assert.Greater(waiting, w[RewardTerm.Crash] + 0.04f, "or it pays to give up");
            Assert.Greater(waiting, After(2f) * w[RewardTerm.Flipped]);
            Assert.Greater(w[RewardTerm.Crash], w[RewardTerm.Fall]);
        }

        /// <summary>
        /// The ladder of the hole and the slot, from the floor in front of the wall. If the penalty for touching the wall is too small, cars ram
        /// the hole and tumble through it. Whoever rams the wall right beside the hole has collected the progress on the way there, and at the slot it may
        /// lie on its side as it should: even so, hovering in front of the hole must be worth more, and flying through it much more.
        /// </summary>
        [Test]
        public void AtAHoleItPaysToFlyThroughCleanlyAndNotToRamTheWall([Values("Hole", "Slot")] string level)
        {
            RewardWeights w = WeightsOf(level);
            float Time(float seconds) => Slowly(w[RewardTerm.Time], seconds, 25f);
            const float forEver = 1e6f, there = 3f, crashes = 4.5f, down = 6f, parked = 8f;     // s after the start
            const float close = 0.92f, near = 0.7f;     // of the way to the hole, and of the distance within which the roof counts, when the nose is at the wall

            float before = After(there) * 0.5f * w[RewardTerm.Progress] * close, through = After(there) * (w[RewardTerm.Through] + w[RewardTerm.Align] + 0.5f * w[RewardTerm.Progress]);
            float waiting = Time(forEver), hovering = before + After(there) * 0.5f * near * w[RewardTerm.Align] + Time(forEver);
            float ramming = before + After(there) * (near * w[RewardTerm.Align] + w[RewardTerm.Crash]) + Time(there), staying = through + Time(forEver);
            float crashing = through + After(crashes) * w[RewardTerm.Crash] + Time(crashes);
            float parking = through + After(down) * 0.5f * w[RewardTerm.Progress] + Time(parked) + After(parked) * w[RewardTerm.Success];
            float tryIt = (hovering - ramming) / (parking - ramming), land = (staying - crashing) / (parking - crashing);
            TestContext.WriteLine($"MEASURED {level}, from the start on: fly through and park {parking:0.00}, fly through and wait {staying:0.00}, fly through and crash {crashing:0.00}, "
                + $"hover in front of the hole {hovering:0.00}, ram the wall beside it {ramming:0.00}, wait on the floor {waiting:0.00}; "
                + $"trying the hole pays once {100f * tryIt:0}% of the flights succeed, landing behind it once {100f * land:0}% do");
            Assert.Greater(parking, staying + 0.3f);
            Assert.Greater(staying, hovering + 0.1f);
            Assert.Greater(hovering, ramming + 0.04f, "or it pays to ram the wall");
            Assert.Greater(hovering, waiting + 0.1f, "taking off must pay at once");
            Assert.Less(tryIt, 0.1f);
            Assert.Less(land, 0.1f);
            Assert.LessOrEqual(w[RewardTerm.Scrape], -0.5f, "whoever scrapes along the edge for half a second must have lost what the hole pays");
        }

        /// <summary>
        /// The ladder of the car park, from the floor in front of it. Whoever dives into the cars beside the free bay has collected the progress on the way
        /// there. Hovering above the bay must be worth more than that, and landing in it much more.
        /// </summary>
        [Test]
        public void AboveTheCarParkItPaysToLandInTheBayAndNotToDiveIntoTheCars()
        {
            RewardWeights w = WeightsOf("CarPark");
            float Time(float seconds) => Slowly(w[RewardTerm.Time], seconds, new LevelCarPark().TimeLimit);
            const float forEver = 1e6f, there = 3f, crashes = 3.5f, parked = 6.5f;      // s after the start
            const float above = 0.87f, high = 0.65f, beside = 0.92f, low = 0.75f;       // of the way to the bay, and of what pointing along it is worth, in the air above it and among the cars

            float waiting = Time(forEver), hovering = After(there) * (above * w[RewardTerm.Progress] + high * w[RewardTerm.Align]) + Time(forEver);
            float crashing = After(crashes) * (beside * w[RewardTerm.Progress] + low * w[RewardTerm.Align] + w[RewardTerm.Crash]) + Time(crashes);
            float parking = After(there) * above * w[RewardTerm.Progress] + After(5f) * (1f - above) * w[RewardTerm.Progress] + After(5f) * w[RewardTerm.Align] + Time(parked) + After(parked) * w[RewardTerm.Success];
            float land = (hovering - crashing) / (parking - crashing);
            TestContext.WriteLine($"MEASURED CarPark, from the start on: land in the bay {parking:0.00}, hover above it {hovering:0.00}, dive into the cars beside it {crashing:0.00}, "
                + $"wait on the floor {waiting:0.00}, crash at once {w[RewardTerm.Crash]:0.00}; landing pays once {100f * land:0}% of the landings succeed");
            Assert.Greater(parking, hovering + 0.3f);
            Assert.Greater(hovering, crashing + 0.04f, "or it pays to dive at the bay");
            Assert.Greater(hovering, waiting + 0.1f, "taking off must pay at once");
            Assert.Less(land, 0.15f);
            Assert.Greater(waiting, w[RewardTerm.Crash] + 0.04f, "or it pays to give up");
            Assert.LessOrEqual(w[RewardTerm.Scrape], -0.5f, "leaning on another car must not be a way to park");
        }

        /// <summary>
        /// The ladder of the two levels with a chain of goals: the rows of pillars, and the ramp and the checks round the loop. However far a car
        /// has got, going on to the end must be worth much more than stopping there, and stopping more than crashing on the way to the next goal.
        /// </summary>
        [Test]
        public void AlongAChainOfGoalsItAlwaysPaysToGoOnAndNeverToCrash([Values("Zigzag", "Loop")] string level)
        {
            RewardWeights w = WeightsOf(level);
            bool loop = level == "Loop";
            // s after the start at which a scripted pilot gets to each goal, the last one being the ring
            float[] at = loop ? Level.LoopChecks.Select(share => 4.5f + 5f * share).Prepend(2f).Append(13f).ToArray() : new[] { 2.5f, 4f, 5.5f, 7f, 11f };
            int goals = at.Length, middle = goals - 1;
            float limit = Level.Create(level).TimeLimit;
            float Time(float seconds) => Slowly(w[RewardTerm.Time], seconds, limit);
            // A part of the pay for pointing the roof towards a check is not earned any more: it points almost there at the check before.
            float step = w[RewardTerm.Progress] / goals, reach = step + (loop ? (0.6f * w[RewardTerm.Align] + w[RewardTerm.Contact]) / middle : w[RewardTerm.Through] / middle);
            float leastGain = float.MaxValue, leastLoss = float.MaxValue, mostChance = 0f;
            for (int passed = 0; passed < goals; passed++)
            {
                float from = passed == 0 ? 0f : at[passed - 1], next = at[passed] - from, end = at[^1] - from;
                float stopping = Time(1e6f), crashing = After(next) * (0.9f * step + w[RewardTerm.Crash]) + Time(next);
                float finishing = Enumerable.Range(passed, goals - passed).Sum(i => After(at[i] - from) * (i < middle ? reach : step)) + Time(end) + After(end) * w[RewardTerm.Success];
                float chance = (stopping - crashing) / (finishing - crashing);
                TestContext.WriteLine($"MEASURED {level}, with {passed} of {goals} goals reached: go on to the end {finishing:0.00}, stop there {stopping:0.00}, crash on the way to the next one {crashing:0.00}; "
                    + $"going on pays once {100f * chance:0}% of the tries succeed");
                (leastGain, leastLoss, mostChance) = (Mathf.Min(leastGain, finishing - stopping), Mathf.Min(leastLoss, stopping - crashing), Mathf.Max(mostChance, chance));
            }
            Assert.Greater(leastGain, 0.3f);
            Assert.Greater(leastLoss, 0.04f, "or it pays to give up");
            Assert.Less(mostChance, 0.15f);
            Assert.LessOrEqual(w[RewardTerm.Scrape], -0.5f, "sliding along a pillar or lying on the track must not be a way through");
        }

        /// <summary>
        /// The ladder of the course. A drive over it takes the better part of a minute, so with the gamma of the small levels the end would be worth nothing at
        /// the start: configs/Course.yaml has another. However many obstacles a car has behind it, it must pay to go on long before most tries succeed.
        /// </summary>
        [Test]
        public void OnTheCourseItAlwaysPaysToTryTheNextObstacle([Values(4f, 7f)] float secondsForEach)
        {
            const float gamma = 0.998f;
            RewardWeights w = WeightsOf(LevelCourse.LevelId);
            float limit = new LevelCourse().TimeLimit;
            float Later(float seconds) => Mathf.Pow(gamma, seconds / Decision);
            float Time(float seconds) => w[RewardTerm.Time] * Decision / limit * (1f - Later(seconds)) / (1f - gamma);
            int obstacles = LevelCourse.Obstacles.Length;
            float way = w[RewardTerm.Progress] / obstacles, done = w[RewardTerm.Checkpoint] / (obstacles - 1);
            float waiting = Time(1e6f), leastGain = float.MaxValue, mostChance = 0f;
            Assert.LessOrEqual(w[RewardTerm.Progress] + w[RewardTerm.Checkpoint] + w[RewardTerm.Align] + w[RewardTerm.Contact] + w[RewardTerm.Through], w[RewardTerm.Success] + 1e-4f);
            for (int passed = 0; passed < obstacles; passed++)
            {
                int left = obstacles - passed;
                float crashing = Later(secondsForEach) * (0.9f * way + w[RewardTerm.Crash]) + Time(secondsForEach);
                float finishing = Enumerable.Range(1, left).Sum(i => Later(i * secondsForEach) * (way + (i < left ? done : w[RewardTerm.Success]))) + Time(left * secondsForEach);
                float chance = (waiting - crashing) / (finishing - crashing);
                TestContext.WriteLine($"MEASURED Course, {secondsForEach} s for each obstacle, {passed} of {obstacles} done: go on to the end {finishing:0.00}, stop there {waiting:0.00}, crash at the next one {crashing:0.00}; "
                    + $"going on pays once {100f * chance:0}% of the tries succeed");
                (leastGain, mostChance) = (Mathf.Min(leastGain, finishing - waiting), Mathf.Max(mostChance, chance));
            }
            Assert.Greater(leastGain, 0.3f);
            Assert.Less(mostChance, 0.15f);
            Assert.Greater(waiting, w[RewardTerm.Crash] + 0.04f, "or it pays to give up");
            Assert.Greater(waiting, Later(2f) * w[RewardTerm.Flipped] + 0.04f);
            Assert.Greater(w[RewardTerm.Crash], w[RewardTerm.Fall]);
            Assert.LessOrEqual(w[RewardTerm.Scrape], -0.5f);
        }

        [Test]
        public void TheStatisticsSayForEveryObstacleHowManyCarsGetPastIt()
        {
            (string name, int goal)[] parts = { ("Zigzag", 2), ("Ramp", 3), ("Parked", 4) };
            (string, float)[] Tried(bool practice, int begun, int reached, bool success) => TrainingStats.PartsTried(parts, practice, begun, reached, success).ToArray();
            CollectionAssert.AreEqual(new[] { ("Zigzag", 1f), ("Ramp", 0f), ("Parked", 0f) }, Tried(false, 0, 3, false), "a drive from the start counts for all of them");
            CollectionAssert.AreEqual(new[] { ("Zigzag", 1f), ("Ramp", 1f), ("Parked", 1f) }, Tried(false, 0, 4, true), "the last goal is reached only with success");
            CollectionAssert.AreEqual(new[] { ("Zigzag", 0f) }, Tried(true, 1, 2, false), "one from further on only for the first obstacle that it had before it");
            CollectionAssert.AreEqual(new[] { ("Ramp", 1f) }, Tried(true, 3, 4, false));
            CollectionAssert.AreEqual(new[] { ("Parked", 0f) }, Tried(true, 4, 4, false));
            Assert.AreEqual(0, new LevelWall().Parts.Count, "other levels have only one obstacle");
            LevelCourse course = new();
            CollectionAssert.AreEqual(course.Parts.Take(course.Parts.Count - 1).Select(p => p.goal), course.Checkpoints);
        }

        /// <summary>
        /// The ladder of the traffic, from the road behind the truck. Cars must not follow it instead of overtaking. Its gate drives away from a car that
        /// stands still, so waiting costs progress as well as time; and following it must be worth more than ramming it, but far less than getting over it.
        /// </summary>
        [Test]
        public void BehindTheTruckItPaysToFlyOverItAndNotToFollowItOrToRamIt()
        {
            RewardWeights w = WeightsOf("Traffic");
            float limit = new LevelTraffic().TimeLimit;
            float Time(float seconds) => Slowly(w[RewardTerm.Time], seconds, limit);
            const float forEver = 1e6f, close = 2f, over = 3f, crashes = 4.5f, down = 6f, parked = 8f;     // s after the start
            const float gate = 18f, behind = 7f, truck = 4f;                                               // m to the gate at the start, m from it at the truck's tail, m/s
            float first = 0.5f * w[RewardTerm.Progress], second = first, near = first * (gate - behind) / gate;

            float standing = Time(forEver) + Slowly(-first * truck / gate * limit, forEver, limit), following = After(close) * near + Time(forEver);
            float ramming = After(close) * (near + w[RewardTerm.Crash]) + Time(close), passed = After(over) * (first + w[RewardTerm.Through]), staying = passed + Time(forEver);
            float crashing = passed + After(crashes) * w[RewardTerm.Crash] + Time(crashes), parking = passed + After(down) * second + Time(parked) + After(parked) * w[RewardTerm.Success];
            float tryIt = (following - ramming) / (parking - ramming), land = (staying - crashing) / (parking - crashing);
            TestContext.WriteLine($"MEASURED Traffic, from the start on: fly over the truck and park {parking:0.00}, fly over it and wait {staying:0.00}, fly over it and crash {crashing:0.00}, "
                + $"follow it {following:0.00}, ram it {ramming:0.00}, stand still {standing:0.00}; overtaking pays once {100f * tryIt:0}% of the flights succeed, landing in front of it once {100f * land:0}% do");
            Assert.Greater(parking, staying + 0.3f);
            Assert.Greater(staying, following + 0.1f);
            Assert.Greater(following, ramming + 0.04f, "or it pays to ram the truck");
            Assert.Greater(following, standing + 0.1f);
            Assert.Less(tryIt, 0.15f);
            Assert.Less(land, 0.15f);
        }

        [Test]
        public void MisspeltRewardNameIsAnError() =>
            Assert.Throws<ArgumentException>(() => RewardWeights.Parse("{\"success\": 1, \"progres\": 0.5}"));

        [Test]
        public void LedgerKeepsTermsApartAndPaysEachRewardOnce()
        {
            var ledger = new RewardLedger(RewardWeights.Parse("{\"success\": 1, \"progress\": 0.5, \"time\": -0.5}"));
            ledger.Add(RewardTerm.Progress, 0.4f);
            ledger.Add(RewardTerm.Time, 0.1f);
            Assert.AreEqual(0.15f, ledger.TakePending(), 1e-6f);
            Assert.AreEqual(0f, ledger.TakePending());
            ledger.Add(RewardTerm.Success);
            Assert.AreEqual(1f, ledger.TakePending());
            Assert.AreEqual(0.2f, ledger.Total(RewardTerm.Progress), 1e-6f);
            Assert.AreEqual(-0.05f, ledger.Total(RewardTerm.Time), 1e-6f);
            Assert.AreEqual(1.15f, ledger.Sum, 1e-6f);
        }

        // ---- landed: within 2 m, under 1 m/s, within 25 degrees, 3 wheels 

        static CarState Car(Vector3 position, float tilt = 0f, float speed = 0f, int wheels = 4) =>
            new(position, Quaternion.Euler(0f, 30f, tilt), Vector3.forward * speed, Vector3.zero, wheels);

        [Test]
        public void LandedNeedsEveryCondition()
        {
            Assert.AreEqual((2f, 1f, 25f, 1f, 3),
                (Episode.GoalRadius, Episode.ParkedSpeed, Episode.ParkedTilt, Episode.ParkedHold, Episode.ParkedWheels));
            var goal = new Goal(new Vector3(5f, 0f, 5f), Vector3.up);
            Vector3 at = goal.CarTarget;
            Assert.IsTrue(Episode.IsParked(Car(at), goal));
            Assert.IsTrue(Episode.IsParked(Car(at + Vector3.right * 1.99f, 24.9f, 0.99f, 3), goal));
            Assert.IsFalse(Episode.IsParked(Car(at + Vector3.right * 2.01f), goal), "too far");
            Assert.IsFalse(Episode.IsParked(Car(at, tilt: 25.1f), goal), "too tilted");
            Assert.IsFalse(Episode.IsParked(Car(at, speed: 1f), goal), "too fast");
            Assert.IsFalse(Episode.IsParked(Car(at, wheels: 2), goal), "too few wheels");
        }

        [Test]
        public void LandedOnACeilingMeansUpsideDown()
        {
            var goal = new Goal(new Vector3(0f, 12f, 0f), Vector3.down);
            Assert.IsTrue(Episode.IsParked(Car(goal.CarTarget, tilt: 180f), goal));
            Assert.IsFalse(Episode.IsParked(Car(goal.CarTarget), goal));
        }

        // ---- episode starts

        [Test]
        public void L1StartsAreInsideThePlatformAndRepeatable([Values(0f, 0.5f, 1f)] float difficulty)
        {
            var level = new LevelDrive();
            float farthest = 0f;
            for (uint seed = 0; seed < 5000; seed++)
            {
                Random a = Random.CreateFromIndex(seed), b = Random.CreateFromIndex(seed);
                EpisodeSetup setup = level.Sample(ref a, difficulty), again = level.Sample(ref b, difficulty);
                Assert.AreEqual((setup.Position, setup.Rotation, setup.Goal.Point), (again.Position, again.Rotation, again.Goal.Point));

                float distance = Vector3.Distance(setup.Position, setup.Goal.CarTarget);
                farthest = Mathf.Max(farthest, distance);
                Assert.GreaterOrEqual(distance, 8f);
                Assert.LessOrEqual(distance, Mathf.Lerp(14f, 60f, difficulty) + 1e-3f);
                Assert.AreEqual(CarSpec.RestHeight, setup.Position.y);
                Assert.AreEqual(Vector3.up, setup.Goal.Normal);
                // A car is 2.3 m from its centre to a corner, and the goal ring is 2 m wide.
                Assert.LessOrEqual(Mathf.Max(Mathf.Abs(setup.Position.x), Mathf.Abs(setup.Position.z)), 25f - 2.3f);
                Assert.LessOrEqual(Mathf.Max(Mathf.Abs(setup.Goal.Point.x), Mathf.Abs(setup.Goal.Point.z)), 25f - 2f);
            }
            TestContext.WriteLine($"MEASURED farthest Drive goal at difficulty {difficulty}: {farthest:0.0} m");
        }

        [Test]
        public void PracticeStartsReachFromParkedToFourMetresAway()
        {
            var level = new LevelDrive();
            int parked = 0, away = 0;
            for (uint seed = 0; seed < 5000; seed++)
            {
                Random random = Random.CreateFromIndex(seed);
                EpisodeSetup whole = level.Sample(ref random, 1f), close = whole.CloseToTheEnd(ref random, level.PlatformHalfSize);
                Assert.AreEqual((false, true, whole.Goal.Point), (whole.Practice, close.Practice, close.Goal.Point));
                Assert.AreEqual(Vector3.Distance(whole.Position, whole.Goal.CarTarget), close.WholeWay, 1e-4f);

                float distance = Vector3.Distance(close.Position, close.Goal.CarTarget);
                Assert.LessOrEqual(distance, 4.3f);
                Assert.GreaterOrEqual(close.Position.y, CarSpec.RestHeight - 1e-4f);
                Assert.LessOrEqual(Vector3.Angle(close.Rotation * Vector3.up, Vector3.up), 22f);
                Assert.LessOrEqual(Mathf.Max(Mathf.Abs(close.Position.x), Mathf.Abs(close.Position.z)), 25f - 2.3f + 1e-4f);
                if (distance < 0.4f && close.Velocity.magnitude < 0.3f) parked++;
                if (distance > Episode.GoalRadius) away++;
            }
            TestContext.WriteLine($"MEASURED practice starts: {parked / 50f:0} of 100 as good as parked, {away / 50f:0} of 100 outside the ring");
            Assert.Greater(parked, 300);
            Assert.Greater(away, 1500);
        }

        // ---- physics numbers that follow from the car's data

        [Test]
        public void SuctionPressesWithExactlyTheWeightInEveryDirection()
        {
            foreach (float upY in new[] { 1f, 0.5f, 0f, -0.5f, -1f })
                Assert.AreEqual(CarSpec.Weight, CarSpec.Weight * upY + CarSpec.Suction(upY), 0.1f);
            Assert.AreEqual(1.8f, 4f * CarSpec.CornerThrust / CarSpec.Weight, 1e-4f);
        }

        // ---- thruster mixing

        [Test]
        public void MixerGivesUpLiftBeforeRotation()
        {
            var a = new float[Act.Count];
            FlightControl.Corners(a, 1f, FlightControl.MaxRoll, 0f);
            CarCommand hardRoll = CarCommand.FromActions(a);
            Assert.AreEqual((0f, 1f, 0f, 1f), (hardRoll.FrontLeft, hardRoll.FrontRight, hardRoll.RearLeft, hardRoll.RearRight));
            FlightControl.Corners(a, 0.6f, 0f, 0f);
            Assert.IsTrue(Enumerable.Range(0, 4).All(i => Mathf.Abs(CarCommand.FromActions(a).Corner(i) - 0.6f) < 1e-5f));
            FlightControl.Corners(a, 0.5f, 0f, 0.5f * FlightControl.MaxPitch);
            CarCommand noseDown = CarCommand.FromActions(a);
            Assert.Greater(noseDown.RearLeft, noseDown.FrontLeft, "positive pitch is nose down, so the rear pushes harder");
        }

        // ---- command line

        [Test]
        public void CommandLineIsReadAndMistakesAreErrors()
        {
            EnvArgs args = EnvArgs.Parse(new[]
            {
                "/path/Rocket Car", "-nographics", "-batchmode", "--mlagents-port", "5005", "-logFile", "x.log",
                "--level", "Drive", "--cars", "50", "--difficulty", "0.25", "--env-seed", "9", "--physics-hz", "100", "--decision-period", "6",
            });
            Assert.AreEqual(("Drive", 50, 0.25f, (uint?)9u, 100, 6), (args.Level, args.Cars, args.Difficulty, args.Seed, args.PhysicsHz, args.DecisionPeriod));

            EnvArgs defaults = EnvArgs.Parse(Array.Empty<string>());
            Assert.AreEqual((50, 3, 1f), (defaults.PhysicsHz, defaults.DecisionPeriod, defaults.Difficulty));
            Assert.IsNull(defaults.Seed);

            Assert.Throws<ArgumentException>(() => EnvArgs.Parse(new[] { "--difficutly", "1" }));
            Assert.Throws<ArgumentException>(() => EnvArgs.Parse(new[] { "--cars" }));
            Assert.Throws<ArgumentException>(() => EnvArgs.Parse(new[] { "--difficulty", "1.5" }));
            string[] evaluation = { "--cars", "10", "--episode-log", "x.csv", "--episodes", "10" };
            Assert.AreEqual(0f, EnvArgs.Parse(evaluation).Practice);
            Assert.IsTrue(EnvArgs.Parse(evaluation).Evaluating);
            Assert.Throws<ArgumentException>(() => EnvArgs.Parse(evaluation.Concat(new[] { "--patience", "3" }).ToArray()), "a test gives every car all its time");
            string[] practice = evaluation.Concat(new[] { "--practice", "0.1" }).ToArray();
            Assert.Throws<ArgumentException>(() => EnvArgs.Parse(practice), "never in an evaluation");
            Assert.Throws<ArgumentException>(() => EnvArgs.Parse(practice.Concat(new[] { "--env-seed", "2000000000" }).ToArray()), "never in an evaluation");
            Assert.IsFalse(EnvArgs.Parse(practice.Concat(new[] { "--env-seed", "7" }).ToArray()).Evaluating, "with a seed of training it is a diagnosis");
            Assert.Throws<ArgumentException>(() => EnvArgs.Parse(new[] { "--fps", "30" }));
            Assert.Throws<ArgumentException>(() => Level.Create("L99"));
        }
    }
}
