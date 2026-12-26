using System.Linq;
using NUnit.Framework;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL.Tests
{
    /// <summary>Every arena, checked with the physics engine: fair starts, reachable goals and openings the car fits through.</summary>
    public sealed class LevelTests
    {
        static readonly string[] Ids = Level.Ids;
        Arena arena;

        [SetUp]
        public void Build()
        {
            Physics.simulationMode = SimulationMode.Script;
            Layers.ApplyCollisionMatrix();
        }

        [TearDown]
        public void Clear()
        {
            arena?.Destroy();
            Physics.simulationMode = SimulationMode.FixedUpdate;
        }

        /// <summary>Would the car's body overlap something here that it can touch? The surface of a loop is for wheels only.</summary>
        static bool Blocked(Vector3 position, Quaternion rotation) => CarSpec.BodyBoxes.Any(box =>
            Physics.OverlapBox(position + rotation * box.center, box.extents, rotation, Layers.WorldMask, QueryTriggerInteraction.Ignore).Any(c => (c.excludeLayers & 1 << Layers.Car) == 0));

        static Quaternion RoofTowards(Vector3 normal, Vector3 nose) =>
            Quaternion.LookRotation(Vector3.ProjectOnPlane(Mathf.Abs(Vector3.Dot(nose, normal)) > 0.9f ? Vector3.up : nose, normal), normal);     // up or down a loop

        [Test]
        public void StartsAreFairAndGoalsCanBeReached([ValueSource(nameof(Ids))] string id, [Values(0f, 0.5f, 1f)] float difficulty)
        {
            Level level = Level.Create(id);
            arena = new Arena(level, Vector3.zero, null, difficulty);
            Assert.LessOrEqual(Mathf.Max(level.PlatformHalfSize.x, level.PlatformHalfSize.y), Observations.HorizontalScale, "the brain cannot tell places further out apart");
            for (uint seed = 0; seed < 300; seed++)
            {
                Random random = Random.CreateFromIndex(seed);
                EpisodeSetup setup = level.Sample(ref random, difficulty);
                Assert.IsFalse(Blocked(setup.Position, setup.Rotation), $"seed {seed} starts inside something at {setup.Position}");
                Assert.IsTrue(Physics.Raycast(setup.Position, Vector3.down, CarSpec.RestHeight + 0.01f, Layers.WorldMask), $"seed {seed} starts off the floor");
                Assert.AreEqual(GoalKind.Park, setup.Goal.Kind, "the last goal must be for parking");
                foreach (Goal goal in setup.Goals)
                {
                    if (goal.Kind == GoalKind.Gate && goal.Opening.x > 12f) continue;    // a whole lane, not a hole
                    Vector3 nose = goal.Kind == GoalKind.Gate ? goal.Facing * Vector3.forward : Vector3.forward;
                    float lift = level is LevelLoop or LevelCourse && goal.Kind == GoalKind.Touch ? Level.LiftOnLoop : 0f;
                    Assert.IsFalse(Blocked(goal.CarTarget + goal.Normal * lift, RoofTowards(goal.Normal, nose)), $"seed {seed}: no room for the car at the {goal.Kind} goal {goal.Point}");
                    if (goal.Kind == GoalKind.Gate) continue;
                    Assert.IsTrue(Physics.Raycast(goal.CarTarget, -goal.Normal, CarSpec.RestHeight + 0.05f, Layers.WorldMask), $"seed {seed}: nothing to stand on at {goal.Point}");
                }
            }
        }

        static readonly string[] WithPractice = Ids.Where(id => Level.Create(id).HasPractice).ToArray();

        [Test]
        public void PracticeStartsAreFree([ValueSource(nameof(WithPractice))] string id, [Values(0f, 0.5f, 1f)] float difficulty)
        {
            Level level = Level.Create(id);
            arena = new Arena(level, Vector3.zero, null, difficulty);
            for (uint seed = 0; seed < 3000; seed++)
            {
                Random random = Random.CreateFromIndex(seed);
                EpisodeSetup whole = level.Sample(ref random, difficulty), later = level.Practise(ref random, whole, difficulty);
                Assert.AreEqual((false, true), (whole.Practice, later.Practice));
                CollectionAssert.AreEqual(whole.Goals, later.Goals);
                int stage = later.Reached;
                Assert.AreEqual(Vector3.Distance(stage == 0 ? whole.Position : whole.Goals[stage - 1].Point, whole.Goals[stage].CarTarget), later.WholeWay, 1e-3f);
                if (level.HasTraffic)
                {
                    arena.RestartTraffic(later.TrafficTime);
                    Physics.SyncTransforms();
                }
                Assert.IsFalse(Blocked(later.Position, later.Rotation), $"seed {seed} starts inside something at {later.Position}, turned {later.Rotation.eulerAngles}, traffic after {later.TrafficTime} s");
                Assert.IsTrue(Physics.Raycast(later.Position, Vector3.down, 30f, Layers.WorldMask), $"seed {seed} starts beside the platform at {later.Position}");
            }
        }

        [Test]
        public void PracticeAtTheWallCoversTheWholeFlight([Values(0f, 1f)] float difficulty)
        {
            var level = new LevelWall();
            float wall = LevelWall.WallHeight(difficulty), fastest = 0f;
            int rolling = 0, climbing = 0, above = 0, descending = 0, parked = 0;
            const int count = 5000;
            for (uint seed = 0; seed < count; seed++)
            {
                Random random = Random.CreateFromIndex(seed);
                EpisodeSetup whole = level.Sample(ref random, difficulty), s = level.Practise(ref random, whole, difficulty);
                float height = s.Position.y - CarSpec.RestHeight, z = s.Position.z;
                Assert.GreaterOrEqual(height, 0f);
                Assert.LessOrEqual(Mathf.Abs(s.Velocity.y), 5.6f);
                fastest = Mathf.Max(fastest, s.Velocity.magnitude);
                if (Mathf.Abs(z) < 3f)
                {
                    above++;
                    Assert.Greater(height, wall + 1.19f, "a good flight clears the wall");
                }
                else if (z < 0f && height < 0.1f) rolling++;
                else if (z < 0f) climbing++;
                else if (Vector3.Distance(s.Position, s.Goal.CarTarget) < Episode.GoalRadius) parked++;
                else descending++;
            }
            TestContext.WriteLine($"MEASURED practice on a {wall} m wall: {100f * rolling / count:0}% rolling up to it, {100f * climbing / count:0}% climbing, {100f * above / count:0}% above it, "
                + $"{100f * descending / count:0}% behind it, {100f * parked / count:0}% in the ring; fastest {fastest:0.0} m/s");
            foreach (int part in new[] { rolling, climbing, above, descending, parked }) Assert.Greater(part, count / 100);
        }

        /// <summary>From every start in the middle of the roll there must be time to finish it: the car falls like a stone meanwhile.</summary>
        [Test]
        public void PracticeOfTheRollLeavesRoomToFinishIt([Values(0f, 1f)] float difficulty)
        {
            var level = new LevelRoll();
            int climbing = 0, rolling = 0, after = 0, tight = 0;
            const int count = 5000;
            for (uint seed = 0; seed < count; seed++)
            {
                Random random = Random.CreateFromIndex(seed);
                EpisodeSetup whole = level.Sample(ref random, difficulty), s = level.Practise(ref random, whole, difficulty);
                if (s.Rolled == 0f) { climbing++; Assert.AreEqual(0f, s.Spin.z); continue; }
                if (s.Rolled > 2f * Mathf.PI - 1e-3f) { after++; Assert.Greater(s.Position.z, 0f); continue; }
                rolling++;
                Assert.Greater(s.Spin.z, 0f);
                (float height, float climb, _) = FlightControl.AfterRoll(s.Position.y, s.Velocity.y, 2f * Mathf.PI - s.Rolled, 0.06f, 1f);    // starting to roll from rest: the slowest case
                if (height < 1f || climb * climb / (2f * 7f) > height) tight++;
            }
            TestContext.WriteLine($"MEASURED practice on Roll, wall {LevelWall.WallHeight(difficulty)} m: {100f * climbing / count:0}% climbing, {100f * rolling / count:0}% rolling "
                + $"({100f * tight / rolling:0}% of them with little room to finish), {100f * after / count:0}% behind the wall with the roll done");
            Assert.Greater(rolling, 0.4f * count);
            Assert.Greater(climbing, 0.1f * count);
            Assert.Greater(after, 0.25f * count);
            Assert.Less(tight, 0.25f * rolling);
        }

        [Test]
        public void TheSlotFitsOnlyACarOnItsSide([Values("Slot", "Course")] string id)
        {
            Level level = Level.Create(id);
            arena = new Arena(level);
            Random random = Random.CreateFromIndex(1);
            Goal slot = level.Sample(ref random, 1f).Goals.First(g => g.Kind == GoalKind.Gate && g.Opening.x < 2f);
            for (float along = -3f; along <= 3f; along += 0.25f)
            {
                Vector3 at = slot.Point + slot.Facing * Vector3.forward * along;
                Assert.IsFalse(Blocked(at, RoofTowards(slot.Normal, slot.Facing * Vector3.forward)), $"on its side, {along} m through");
            }
            Assert.IsTrue(Blocked(slot.Point, slot.Facing), "upright it must not fit");
        }

        [Test]
        public void HarderMeansSmallerHolesHigherWallsAndMoreParkedCars()
        {
            Assert.Greater(LevelHole.Opening(0f).x, LevelHole.Opening(1f).x);
            Assert.Greater(LevelSlot.Opening(0f).x, LevelSlot.Opening(1f).x);
            Assert.AreEqual((1f, 4f), (LevelWall.WallHeight(0f), LevelWall.WallHeight(1f)));
            Assert.Less(new LevelCarPark().Vehicles(0f).Length, new LevelCarPark().Vehicles(1f).Length);
            Assert.AreEqual((Level.BayWidth, 0f), (LevelCarPark.Apart(0f), LevelCarPark.Apart(1f)));
            float widestSlot = LevelSlot.Opening(0f).x, width = CarSpec.BodyBoxes.Max(b => b.size.x);
            TestContext.WriteLine($"MEASURED slot {widestSlot:0.0} to {LevelSlot.Opening(1f).x:0.0} m wide for a car {width:0.00} m wide and {CarSpec.Roof - CarSpec.Underside:0.00} m tall");
        }

        /// <summary>The task is to fly over the parked cars. If there were a gap to drive through, a car would sooner or later find it.</summary>
        [Test]
        public void NobodyCanDriveIntoTheCarPark([Values(0f, 0.3f, 0.7f, 1f)] float difficulty)
        {
            var level = new LevelCarPark();
            arena = new Arena(level, Vector3.zero, null, difficulty);
            float track = CarSpec.WheelMounts.Max(w => w.x), furthest = level.PlatformHalfSize.x - track;
            for (float x = -furthest; x <= furthest; x += 0.05f)
                foreach (float heading in new[] { 0f, 20f, -20f, 90f })
                    Assert.IsTrue(Blocked(new Vector3(x, CarSpec.RestHeight, LevelCarPark.Rows[0]), Quaternion.Euler(0f, heading, 0f)), $"a car gets through the first row at x = {x}, turned {heading}");
        }

        [Test]
        public void ACarFitsWhereverItCountsAsParkedInTheBay()
        {
            var level = new LevelCarPark();
            arena = new Arena(level);
            Random random = Random.CreateFromIndex(1);
            Goal bay = level.Sample(ref random, 1f).Goal;
            int counted = 0;
            float widest = 0f, longest = 0f, most = 0f;
            for (int i = 0; i < 20000; i++)
            {
                float turn = random.NextFloat(-30f, 30f), x = random.NextFloat(-1f, 1f), z = random.NextFloat(-1.5f, 1.5f);
                Quaternion rotation = Quaternion.Euler(0f, turn + (i % 2 == 0 ? 0f : 180f), 0f);
                var car = new CarState(bay.CarTarget + new Vector3(x, 0f, z), rotation, Vector3.zero, Vector3.zero, 4);
                if (!Episode.IsParked(car, bay)) continue;
                counted++;
                (widest, longest, most) = (Mathf.Max(widest, Mathf.Abs(x)), Mathf.Max(longest, Mathf.Abs(z)), Mathf.Max(most, Mathf.Abs(turn)));
                Assert.IsFalse(Blocked(car.Position + 0.02f * Vector3.up, rotation), $"no room at {x}, {z}, turned {turn}");
            }
            TestContext.WriteLine($"MEASURED parked in a bay of {bay.Lines.x} x {bay.Lines.y} m: up to {widest:0.00} m off to the side, {longest:0.00} m along it, {most:0} degrees askew");
            Assert.Greater(counted, 1000);
        }

        [Test]
        public void ChangingTheDifficultyRebuildsTheObstaclesAndNothingElse()
        {
            arena = new Arena(new LevelWall(), Vector3.zero, null, 0f);
            bool Hit(float height) => Physics.Raycast(new Vector3(0f, height, -10f), Vector3.forward, 15f, Layers.WorldMask);
            Assert.IsFalse(Hit(3f));
            arena.SetDifficulty(1f);
            Assert.IsTrue(Hit(3f), "the new wall must be solid at once, before the next physics step");
            arena.SetDifficulty(0f);
            Assert.IsFalse(Hit(3f), "and the old one must be gone at once");
            Assert.AreEqual(1, Object.FindObjectsByType<BoxCollider>(FindObjectsSortMode.None).Count(c => c.name == "Platform"));
        }

        [Test]
        public void TrafficDrivesAtItsSpeedAndComesRoundAgain()
        {
            arena = new Arena(new LevelTraffic());
            Assert.IsTrue(arena.NearestTraffic(new Vector3(2.3f, 0f, -40f), out Vector3 truck, out Vector3 speed));
            Assert.AreEqual(4f, speed.z, 1e-3f);
            void Drive(float seconds)
            {
                for (int i = 0; i < Mathf.RoundToInt(seconds / 0.02f); i++)
                {
                    arena.AdvanceTraffic(0.02f);
                    Physics.Simulate(0.02f);
                }
            }
            Drive(3f);
            arena.NearestTraffic(new Vector3(2.3f, 0f, -40f), out Vector3 later, out _);
            Assert.AreEqual(12f, later.z - truck.z, 0.05f);
            Drive(25f);    // once round: 100 m at 4 m/s
            arena.NearestTraffic(new Vector3(2.3f, 0f, truck.z + 12f), out later, out _);
            Assert.AreEqual(truck.z + 12f, later.z, 0.2f);
            arena.AdvanceTraffic(0.02f);
            arena.RestartTraffic();
            Physics.Simulate(0.02f);
            arena.NearestTraffic(new Vector3(2.3f, 0f, -40f), out later, out _);
            Assert.AreEqual(truck.z, later.z, 1e-3f, "it must not go on to where it was sent before the restart");
            arena.RestartTraffic(3f);
            Drive(2f);
            Assert.AreEqual(truck.z + 20f, arena.VehicleAt(LevelTraffic.Truck).z, 0.05f, "as if it had been driving for three seconds already");
        }
    }
}
