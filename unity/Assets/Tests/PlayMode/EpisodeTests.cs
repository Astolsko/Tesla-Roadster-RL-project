using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>How an attempt is judged and paid, using made-up car states so each rule is tested alone.</summary>
    public sealed class EpisodeTests : PhysicsRig
    {
        protected override Level Level => new LevelDrive();

        static readonly RewardWeights Weights = RewardWeights.Parse(
            "{\"success\": 1, \"progress\": 0.5, \"time\": -0.5, \"fall\": -1, \"crash\": -0.2, \"flipped\": -0.5, \"landing\": 0.1, \"centre\": 0.3, \"approach\": 0.5}");

        Episode episode;
        Vector3 start, goal;

        [SetUp]
        public void Begin()
        {
            episode = new Episode(Arena, Weights);
            episode.Begin(EpisodeSetup.OnFloor(new Vector2(-10f, 0f), 0f, new Vector2(10f, 0f)), AddParkedCar());
            start = new Vector3(-10f, CarSpec.RestHeight, 0f);
            goal = new Vector3(10f, CarSpec.RestHeight, 0f);
        }

        Outcome Tick(Vector3 position, float tilt = 0f, float speed = 5f, int wheels = 4, float impact = 0f) =>
            episode.Tick(new CarState(position, Quaternion.Euler(0f, 0f, tilt), Vector3.right * speed, Vector3.zero, wheels), impact, default, Dt);

        [Test]
        public void DrivingAwayCostsExactlyWhatApproachingEarned()
        {
            for (int trip = 0; trip < 5; trip++)
            {
                for (int i = 0; i <= 50; i++) Tick(Vector3.Lerp(start, goal, i / 60f));
                for (int i = 50; i >= 0; i--) Tick(Vector3.Lerp(start, goal, i / 60f) + Vector3.forward * Mathf.Sin(i / 50f * Mathf.PI) * 6f);
            }
            Assert.AreEqual(0f, episode.Rewards.Total(RewardTerm.Progress), 1e-4f);
            Assert.AreEqual(5 * 0.5f * 50f / 60f, episode.Rewards.Total(RewardTerm.Approach), 1e-3f, "paid for approaching alone, the same trips earn more than success");
        }

        [Test]
        public void ParkingInTheMiddleEarnsMoreThanAtTheEdgeAndOnlyParkingDoes([Values(0f, 1f, 1.9f)] float off)
        {
            Vector3 place = goal + Vector3.left * off;
            for (int i = 0; i < 49; i++) Tick(place, speed: 0f);
            Assert.AreEqual(0f, episode.Rewards.Total(RewardTerm.Centre), "not parked yet");
            Assert.AreEqual(Outcome.Success, Tick(place, speed: 0f));
            Assert.AreEqual(0.3f * (1f - off / 2f), episode.Rewards.Total(RewardTerm.Centre), 1e-4f);
            Assert.AreEqual(1f, episode.Rewards.Total(RewardTerm.Success));
        }

        [Test]
        public void ReachingTheGoalPaysTheFullProgressRewardOnce()
        {
            for (int i = 0; i <= 100; i++) Tick(Vector3.Lerp(start, goal, i / 100f));
            Assert.AreEqual(0.5f, episode.Rewards.Total(RewardTerm.Progress), 1e-4f);
        }

        [Test]
        public void AWheelOnTheGoalPaysOnceAndGivesItBackWhenItLifts()
        {
            float Landing() => episode.Rewards.Total(RewardTerm.Landing);
            Tick(start, wheels: 4);
            Assert.AreEqual(0f, Landing(), "only at the goal");
            for (int hop = 0; hop < 20; hop++)
            {
                Tick(goal, wheels: 2);
                Assert.AreEqual(0.05f, Landing(), 1e-5f);
                Tick(goal, wheels: 4);
                Assert.AreEqual(0.1f, Landing(), 1e-5f);
                Tick(goal, wheels: 0);
                Assert.AreEqual(0f, Landing(), 1e-5f, "hopping");
            }
            Tick(goal, wheels: 4);
            Tick(start, wheels: 4);
            Assert.AreEqual(0f, Landing(), 1e-5f, "driving through");
        }

        [Test]
        public void SuccessNeedsAFullSecondWithoutABreak()
        {
            for (int i = 0; i < 40; i++) Assert.AreEqual(Outcome.Running, Tick(goal, speed: 0f));
            Assert.AreEqual(Outcome.Running, Tick(goal, speed: 1.5f));   // moved: the second starts again
            for (int i = 0; i < 49; i++) Assert.AreEqual(Outcome.Running, Tick(goal, speed: 0f));
            Assert.AreEqual(Outcome.Success, Tick(goal, speed: 0f));
            Assert.AreEqual(1f, episode.Rewards.Total(RewardTerm.Success));
        }

        [Test]
        public void FallingOrLeavingTheAreaEndsIt([Values(0, 1, 2)] int way)
        {
            Vector3[] outside = { new(0f, -4.1f, 0f), new(37.1f, 5f, 0f), new(0f, 40.1f, 0f) };
            Assert.AreEqual(Outcome.Fall, Tick(outside[way], wheels: 0));
            Assert.AreEqual(-1f, episode.Rewards.Total(RewardTerm.Fall));
        }

        [Test]
        public void HardBodyContactIsACrashAndAGentleTouchIsNot()
        {
            Assert.AreEqual(Outcome.Running, Tick(start, impact: 2.9f));
            Assert.AreEqual(Outcome.Crash, Tick(start, impact: 3.1f));
            Assert.AreEqual(-0.2f, episode.Rewards.Total(RewardTerm.Crash), 1e-6f);
        }

        [Test]
        public void TwoSecondsOnItsBackEndsIt()
        {
            int steps = 1;
            while (Tick(start, tilt: 180f, speed: 0f, wheels: 0) == Outcome.Running) steps++;
            Assert.AreEqual(Outcome.Flipped, episode.Outcome);
            Assert.AreEqual(100, steps, 1);   // 2 s at 50 Hz
            Assert.AreEqual(-0.5f, episode.Rewards.Total(RewardTerm.Flipped));
        }

        [Test]
        public void RunningOutOfTimeCostsHalfAPoint()
        {
            int steps = 1;
            while (Tick(start) == Outcome.Running) steps++;
            Assert.AreEqual(Outcome.Timeout, episode.Outcome);
            Assert.AreEqual(1000, steps, 1);   // 20 s at 50 Hz
            Assert.AreEqual(-0.5f, episode.Rewards.Total(RewardTerm.Time), 1e-3f);
            Assert.AreEqual(-0.5f, episode.Rewards.Sum, 1e-3f);
        }

        // ---- several goals in a row

        /// <summary>Through a gate at x = 0, up to a marker, then park.</summary>
        Episode Course()
        {
            var course = new Episode(Arena, Weights);
            EpisodeSetup setup = EpisodeSetup.OnFloor(new Vector2(-10f, 0f), 90f,
                Goal.Gate(new Vector3(0f, 5f, 0f), 90f, new Vector2(4f, 3f), Vector3.up),
                new Goal(new Vector3(6f, 12f, 0f), Vector3.down, GoalKind.Touch), EpisodeSetup.FloorGoal(10f, 0f));
            course.Begin(setup, Fleet.Cars[0]);
            return course;
        }

        static CarState At(float x, float y, float z = 0f, float roll = 0f, float speed = 5f, int wheels = 0) =>
            new(new Vector3(x, y, z), Quaternion.Euler(0f, 0f, roll), Vector3.right * speed, Vector3.zero, wheels);

        [Test]
        public void GoalsCountOnlyInOrderAndOnlyWhenDoneRight()
        {
            Episode e = Course();
            void Go(params CarState[] states) { foreach (CarState s in states) e.Tick(s, 0f, default, Dt); }
            Go(At(6f, 12f - CarSpec.RestHeight, roll: 180f, wheels: 4), At(10f, CarSpec.RestHeight, speed: 0f, wheels: 4));
            Assert.AreEqual(0, e.Stage, "later goals do not count yet");
            Go(At(-1f, 7f), At(1f, 7f));
            Assert.AreEqual(0, e.Stage, "above the opening");
            Go(At(1f, 5f), At(-1f, 5f));
            Assert.AreEqual(0, e.Stage, "backwards");
            Go(At(1f, 5.5f, 1f));
            Assert.AreEqual(1, e.Stage);
            Go(At(6f, 12f - CarSpec.RestHeight, wheels: 4));
            Assert.AreEqual(1, e.Stage, "not upside down");
            Go(At(6f, 12f - CarSpec.RestHeight, roll: 180f));
            Assert.AreEqual(1, e.Stage, "not touching");
            Go(At(6f, 12f - CarSpec.RestHeight, roll: 180f, wheels: 3));
            Assert.AreEqual(2, e.Stage, "touching the marker is enough, even while moving");
            Assert.AreEqual(0f, e.Rewards.Total(RewardTerm.Landing), "it counts only where the car must park");
            Assert.AreEqual(Outcome.Running, e.Outcome);
            for (int i = 0; i < 50; i++) Go(At(10f, CarSpec.RestHeight, speed: 0f, wheels: 4));
            Assert.AreEqual((Outcome.Success, 3), (e.Outcome, e.Stage));
            Assert.AreEqual(0.1f, e.Rewards.Total(RewardTerm.Landing), 1e-5f);
        }

        [Test]
        public void EveryGatePaysItsShareOnceAndScrapingCostsByTheSecond()
        {
            var weights = RewardWeights.Parse("{\"success\": 1, \"through\": 0.2, \"scrape\": -0.5}");
            var flight = new Episode(Arena, weights);
            Goal Gate(float x) => Goal.Gate(new Vector3(x, 2f, 0f), 90f, new Vector2(3f, 3f), Vector3.up);
            flight.Begin(EpisodeSetup.OnFloor(new Vector2(-10f, 0f), 90f, Gate(-4f), Gate(4f), EpisodeSetup.FloorGoal(10f, 0f)), AddParkedCar());
            void Fly(float x, bool scrapes = false) =>
                flight.Tick(new CarState(new Vector3(x, 2f, 0f), Quaternion.Euler(0f, 90f, 0f), Vector3.right * 5f, Vector3.zero, 0, scrapes), 0f, default, Dt);
            float Paid(RewardTerm term) => flight.Rewards.Total(term);

            for (float x = -10f; x < 0f; x += 0.1f) Fly(x);
            Assert.AreEqual(0.1f, Paid(RewardTerm.Through), 1e-5f, "one of two gates");
            for (float x = 0f; x > -8f; x -= 0.1f) Fly(x);
            for (float x = -8f; x < 0f; x += 0.1f) Fly(x);
            Assert.AreEqual(0.1f, Paid(RewardTerm.Through), 1e-5f, "back and through once more: not paid again");
            for (float x = 0f; x < 6f; x += 0.1f) Fly(x);
            Assert.AreEqual(0.2f, Paid(RewardTerm.Through), 1e-5f);
            Assert.AreEqual(0f, Paid(RewardTerm.Scrape));
            for (int i = 0; i < 25; i++) Fly(6f, scrapes: true);
            Assert.AreEqual(-0.5f * 25 * Dt, Paid(RewardTerm.Scrape), 1e-5f, "half a second against something");
        }

        [Test]
        public void AWholeCoursePaysTheSameProgressAsASingleGoal()
        {
            Episode e = Course();
            Vector3[] route = { new(-10f, CarSpec.RestHeight, 0f), new(0.01f, 5f, 0f), new(6f, 12f - CarSpec.RestHeight, 0f), new(10f, CarSpec.RestHeight, 0f) };
            for (int leg = 0; leg < 3; leg++)
                for (int i = 1; i <= 50; i++)
                {
                    Vector3 p = Vector3.Lerp(route[leg], route[leg + 1], i / 50f);
                    e.Tick(At(p.x, p.y, p.z, roll: leg == 1 ? 180f : 0f, wheels: i == 50 ? 4 : 0), 0f, default, Dt);
                }
            Assert.AreEqual(2, e.Stage);
            Assert.AreEqual(0.5f, e.Rewards.Total(RewardTerm.Progress), 0.01f);
        }

        [Test]
        public void AWideGateIsAimedAtWhereTheCarIs()
        {
            Goal gate = Goal.Gate(new Vector3(0f, 3f, 10f), 0f, new Vector2(30f, 6f), Vector3.up);
            Assert.Less(Vector3.Distance(new Vector3(-8f, 2f, 10f), gate.TargetFrom(new Vector3(-8f, 2f, -5f))), 1e-4f);
            Assert.Less(Vector3.Distance(new Vector3(13.7f, 4.7f, 10f), gate.TargetFrom(new Vector3(20f, 9f, 0f))), 1e-4f, "stays clear of the edges");
            Goal slot = Goal.Gate(new Vector3(0f, 5.5f, 0f), 0f, new Vector2(1.6f, 5f), Vector3.right);
            Assert.AreEqual(0f, slot.TargetFrom(new Vector3(4f, 5f, -5f)).x, 1e-5f, "the middle of a narrow one");
        }

        [Test]
        public void FactsDescribeTheFlight()
        {
            CarCommand hover = default;
            for (int i = 0; i < 4; i++) hover.FrontLeft = hover.FrontRight = hover.RearLeft = hover.RearRight = 1f / CarSpec.LiftToWeight;
            for (int i = 1; i <= 25; i++) episode.Tick(At(-10f + i * 0.4f, CarSpec.RestHeight + i * 0.2f), 0f, hover, Dt);
            episode.Tick(new CarState(new Vector3(0f, CarSpec.RestHeight + 5f, 0f), Quaternion.identity, new Vector3(3f, -2f, 0f), Vector3.zero, 0), 0f, hover, Dt);
            episode.Tick(At(0f, CarSpec.RestHeight, roll: 10f, wheels: 4), 0f, default, Dt);
            EpisodeFacts f = episode.Facts;
            Assert.AreEqual(5f, f.MaxHeight, 1e-3f);
            Assert.AreEqual(0.52f, f.AirTime, 1e-3f);
            Assert.AreEqual(0.52f, f.FuelUsed, 1e-3f);       // seconds of hovering
            Assert.AreEqual(2f, f.LandingSpeed, 0.6f);       // straight into the ground, the instant before
            Assert.AreEqual(10f, f.LandingTilt, 0.1f);
            Assert.AreEqual(10f, f.FinalDistance, 1e-3f);
            Assert.IsTrue(float.IsNaN(f.ArrivalSpeed), "never reached the goal");
        }

        [Test]
        public void EdgeDistancesFollowTheNose()
        {
            var edges = new float[4];   // ahead, right, behind, left
            Arena.EdgeDistances(new Vector3(5f, 0f, -10f), Vector3.forward, edges);
            CollectionAssert.AreEqual(new[] { 35f, 20f, 15f, 30f }, edges);
            Arena.EdgeDistances(new Vector3(5f, 0f, -10f), Vector3.right, edges);
            CollectionAssert.AreEqual(new[] { 20f, 15f, 30f, 35f }, edges);
            Arena.EdgeDistances(Vector3.zero, new Vector3(1f, 0f, 1f), edges);
            Assert.AreEqual(25f * Mathf.Sqrt(2f), edges[0], 1e-3f);
            Arena.EdgeDistances(new Vector3(26f, 0f, 0f), Vector3.forward, edges);
            CollectionAssert.AreEqual(new float[4], edges);
        }
    }
}
