using NUnit.Framework;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL.Tests
{
    /// <summary>What counts on the two levels with other vehicles: over the truck and not past it, and between the lines of the bay.</summary>
    public sealed class TrafficTests : PhysicsRig
    {
        static readonly RewardWeights Weights = RewardWeights.Parse("{\"success\": 1, \"progress\": 0.4, \"through\": 0.2, \"align\": 0.1}");
        protected override Level Level => new LevelTraffic();

        Episode episode;

        Episode Begin(Arena arena, in EpisodeSetup setup)
        {
            episode = new Episode(arena, Weights);
            arena.RestartTraffic(setup.TrafficTime);
            episode.Begin(setup, AddParkedCar());
            return episode;
        }

        static EpisodeSetup Start(Level level)
        {
            Random random = Random.CreateFromIndex(3);
            return level.Sample(ref random, 1f);
        }

        /// <summary>Drives past the truck in a straight line and says how many goals that was worth.</summary>
        int Overtake(float side, float height)
        {
            Episode e = Begin(Arena, Start(Level));
            Vector3 truck = Arena.VehicleAt(LevelTraffic.Truck);
            for (float ahead = -10f; ahead <= 10f && e.Outcome == Outcome.Running; ahead += 0.2f)
            {
                Arena.AdvanceTraffic(Dt);
                Physics.Simulate(Dt);
                truck = Arena.VehicleAt(LevelTraffic.Truck);
                e.Tick(new CarState(new Vector3(truck.x + side, height, truck.z + ahead), Quaternion.identity, 10f * Vector3.forward, Vector3.zero, 0), 0f, default, Dt);
            }
            return e.Stage;
        }

        [Test]
        public void OvertakingCountsOnlyAboveTheTruckAndNotTooHigh()
        {
            float roof = LevelTraffic.Roof;
            Assert.AreEqual(3.5f, roof, 1e-4f);
            Assert.AreEqual(1, Overtake(0f, roof + 1.5f));
            Assert.AreEqual(1, Overtake(1f, roof + 1.5f), "a little to one side");
            Assert.AreEqual(1, Overtake(0f, roof + LevelTraffic.Band - 0.1f));
            Assert.AreEqual(0, Overtake(0f, roof + LevelTraffic.Band + 0.1f), "too high: or cars could go into space to get past it");
            Assert.AreEqual(0, Overtake(-3f, CarSpec.RestHeight), "round it on the other lane");
            Assert.AreEqual(0, Overtake(-3f, roof + 1.5f), "in the air, but beside it");
        }

        [Test]
        public void FollowingTheTruckEarnsNothingAndWaitingCosts()
        {
            float Earned(float carSpeed)
            {
                Episode e = Begin(Arena, Start(Level));
                Vector3 at = e.Facts.Start;
                for (int i = 0; i < 300; i++)
                {
                    Arena.AdvanceTraffic(Dt);
                    Physics.Simulate(Dt);
                    at.z += carSpeed * Dt;
                    e.Tick(new CarState(at, Quaternion.identity, carSpeed * Vector3.forward, Vector3.zero, 4), 0f, default, Dt);
                }
                return e.Rewards.Total(RewardTerm.Progress);
            }
            Assert.AreEqual(0f, Earned(4f), 0.01f, "as fast as the truck");
            Assert.Less(Earned(0f), -0.1f, "the truck drives away");
        }

        [Test]
        public void InTheBayAllOfTheCarHasToBeBetweenTheLines()
        {
            var level = new LevelCarPark();
            Goal bay = Start(level).Goal, ring = EpisodeSetup.FloorGoal(bay.Point.x, bay.Point.z);
            CarState At(float x, float z, float turn = 0f) => new(bay.CarTarget + new Vector3(x, 0f, z), Quaternion.Euler(0f, turn, 0f), Vector3.zero, Vector3.zero, 4);
            Assert.IsTrue(bay.IsBay && !ring.IsBay);
            Assert.IsTrue(Episode.IsParked(At(0f, 0f), bay));
            Assert.IsTrue(Episode.IsParked(At(0f, 0f, 180f), bay), "either way round");
            Assert.IsTrue(Episode.IsParked(At(0.5f, 0.6f), bay));
            Assert.IsTrue(Episode.IsParked(At(0f, 0f, 15f), bay));
            Assert.IsFalse(Episode.IsParked(At(0.55f, 0f), bay), "over the line at the side");
            Assert.IsFalse(Episode.IsParked(At(0f, 0.7f), bay), "sticks out into the lane");
            Assert.IsFalse(Episode.IsParked(At(0f, 0f, 20f), bay), "askew");
            Assert.IsFalse(Episode.IsParked(At(0f, 0f, 90f), bay));
            Assert.IsTrue(Episode.IsParked(At(0.55f, 1.8f, 90f), ring), "a ring on an open floor has no lines");
            Assert.IsFalse(Episode.IsParked(At(0f, 2.1f), ring));
        }

        [Test]
        public void PointingAlongTheBayIsPaidNearItAndTakenBackOnLeaving()
        {
            var level = new LevelCarPark();
            var arena = new Arena(level, new Vector3(200f, 0f, 0f));
            Episode e = Begin(arena, Start(level));
            Vector3 bay = e.Goal.CarTarget;
            void Tick(float height, float turn) => e.Tick(new CarState(bay + height * Vector3.up, Quaternion.Euler(0f, turn, 0f), Vector3.zero, Vector3.zero, 0), 0f, default, Dt);
            float Paid() => e.Rewards.Total(RewardTerm.Align);
            Assert.AreEqual(0f, Paid());
            Tick(4f, 90f);
            Assert.AreEqual(0f, Paid(), 1e-4f, "across it");
            Tick(4f, 0f);
            Assert.AreEqual(0.05f, Paid(), 1e-4f, "half as much from half as far");
            Tick(4f, 180f);
            Assert.AreEqual(0.05f, Paid(), 1e-4f, "either way round");
            Tick(0f, 0f);
            Assert.AreEqual(0.1f, Paid(), 1e-4f);
            Tick(9f, 0f);
            Assert.AreEqual(0f, Paid(), 1e-4f);
            arena.Destroy();
        }
    }
}
