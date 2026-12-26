using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>What the wall adds to the rewards, using made-up car states so each rule is tested alone.</summary>
    public sealed class WallTests : PhysicsRig
    {
        protected override Level Level => new LevelWall();     // at the hardest difficulty: 4 m high, across z = 0

        static readonly RewardWeights Weights = RewardWeights.Parse(
            "{\"success\": 1, \"progress\": 0.5, \"time\": -0.5, \"fall\": -1, \"crash\": -0.6, \"flipped\": -0.6, \"height\": 0.3, \"startside\": -0.4, \"around\": -0.9}");

        Episode episode;
        RocketCar car;

        [SetUp]
        public void Begin()
        {
            car = AddParkedCar(0f, -20f);
            episode = new Episode(Arena, Weights);
            episode.Begin(EpisodeSetup.OnFloor(new Vector2(0f, -20f), 0f, new Vector2(0f, 20f)), car);
        }

        /// <summary>Height is that of the wheels above the floor.</summary>
        Outcome Tick(float z, float height = 0f, float x = 0f) => episode.Tick(
            new CarState(new Vector3(x, CarSpec.RestHeight + height, z), Quaternion.identity, Vector3.forward * 5f, Vector3.zero, height > 0f ? 0 : 4), 0f, default, Dt);

        float Height => episode.Rewards.Total(RewardTerm.Height);

        [Test]
        public void ClimbingAtTheWallIsPaidOnceAndOnlyUpToAMetreAboveIt()
        {
            Assert.AreEqual(4f, Arena.Barrier.Value.Height);
            Tick(-10f, 1f);
            Assert.AreEqual(0.3f / 5f, Height, 1e-5f, "a fifth of the way up to 5 m");
            for (int hop = 0; hop < 20; hop++)
            {
                Tick(-10f, 0f);
                Tick(-10f, 1f);
            }
            Assert.AreEqual(0.3f / 5f, Height, 1e-5f, "hopping earns nothing more");
            Tick(-8f, 5f);
            Assert.AreEqual(0.3f, Height, 1e-5f);
            Tick(-6f, 9f);
            Assert.AreEqual(0.3f, Height, 1e-5f, "higher is not better");
        }

        [Test]
        public void ClimbingElsewhereIsNotPaid()
        {
            Tick(-15.5f, 5f);
            Assert.AreEqual(0f, Height, "too far away");
            Tick(1f, 5f);
            Assert.AreEqual(0f, Height, "behind the wall");
        }

        [Test]
        public void TheStartSideCostsAsLongAsTheCarStays()
        {
            for (int i = 0; i < 250; i++) Tick(-3f);
            Assert.AreEqual(-0.1f, episode.Rewards.Total(RewardTerm.StartSide), 1e-4f, "5 of 20 seconds");
            Assert.IsFalse(episode.PastWall);
            for (int i = 0; i < 250; i++) Tick(3f, 5f);
            Assert.AreEqual(-0.1f, episode.Rewards.Total(RewardTerm.StartSide), 1e-4f, "not behind the wall");
            Assert.IsTrue(episode.PastWall);
            Assert.AreEqual(-0.25f, episode.Rewards.Total(RewardTerm.Time), 1e-4f, "time costs on both sides");
        }

        [Test]
        public void GoingRoundTheWallEndsItAndGoingOverDoesNot([Values(-1f, 1f)] float side)
        {
            Tick(-1f, 5f, 19.9f * side);
            Assert.AreEqual(Outcome.Running, Tick(1f, 5f, 19.9f * side), "above the wall's end");
            Assert.AreEqual(Outcome.Running, Tick(1f, 5f, 21f * side), "beside the platform, but behind the wall");
            Tick(-1f, 5f, 21f * side);
            Assert.AreEqual(Outcome.Fall, Tick(1f, 5f, 21f * side));
            Assert.AreEqual((-0.9f, 0f), (episode.Rewards.Total(RewardTerm.Around), episode.Rewards.Total(RewardTerm.Fall)), "one penalty, not two");
        }

        // ---- patience

        [Test]
        public void PatienceCutsOffOnlyCarsThatGetNowhere()
        {
            Episode Patient(float patience)
            {
                var e = new Episode(Arena, Weights, patience);
                e.Begin(EpisodeSetup.OnFloor(new Vector2(0f, -20f), 0f, new Vector2(0f, 20f)), car);
                return e;
            }
            int StepsUntilTheEnd(Episode e, System.Func<float, (float z, float height)> at)
            {
                for (int i = 1; ; i++)
                {
                    (float z, float height) = at(i * Dt);
                    if (e.Tick(new CarState(new Vector3(0f, CarSpec.RestHeight + height, z), Quaternion.identity, Vector3.forward, Vector3.zero, height > 0f ? 0 : 4), 0f, default, Dt)
                        == Outcome.Running) continue;
                    Assert.AreEqual(Outcome.Timeout, e.Outcome);
                    return i;
                }
            }
            Assert.AreEqual(150, StepsUntilTheEnd(Patient(3f), _ => (-20f, 0f)), 1, "standing: 3 s");
            Assert.AreEqual(1000, StepsUntilTheEnd(Patient(0f), _ => (-20f, 0f)), 1, "without patience all 20 s");
            Assert.AreEqual(1000, StepsUntilTheEnd(Patient(3f), t => (-20f + 0.5f * t, 0f)), 1, "slow, but it gets there");
            Assert.AreEqual(250, StepsUntilTheEnd(Patient(3f), t => (-20f + 5f * Mathf.Min(t, 2f), 0f)), 5, "drives for 2 s, then waits for 3");
            Assert.AreEqual(218, StepsUntilTheEnd(Patient(3f), t => (-20f - Mathf.Sin(3f * t), 0f)), 5, "to and fro gets it a metre closer once, after 1.4 s, and never again");
            Assert.AreEqual(400, StepsUntilTheEnd(Patient(3f), t => (-5f, Mathf.Min(5f, t))), 180, "climbing in front of the wall is getting on");
        }

        [Test]
        public void WhatAPracticeStartIsGivenIsNotPaid()
        {
            EpisodeSetup setup = EpisodeSetup.OnFloor(new Vector2(0f, -6f), 0f, new Vector2(0f, 20f));
            setup.Position.y += 2.5f;
            (setup.Practice, setup.WholeWay) = (true, 40f);
            episode.Begin(setup, car);
            Tick(-6f, 2.5f);
            Assert.AreEqual(0f, Height);
            Tick(-5f, 3.5f);
            Assert.AreEqual(0.3f / 5f, Height, 1e-5f, "only what it climbs itself");
        }

        // ---- one full roll in the flight over the wall

        const float Turn = 2f * Mathf.PI;

        /// <summary>Flies from z to z while turning over, then stands on its wheels again.</summary>
        void Fly(Episode e, float fromZ, float toZ, float turns, float height = 6f, float landAt = float.NaN, float touchesAt = -1f)
        {
            const int steps = 50;
            for (int i = 0; i <= steps; i++)
            {
                float share = i / (float)steps;
                e.Tick(new CarState(new Vector3(0f, CarSpec.RestHeight + height, Mathf.Lerp(fromZ, toZ, share)), Quaternion.Euler(0f, 0f, 360f * turns * share),
                    Vector3.forward * 5f, new Vector3(0f, 0f, turns * Turn / (steps + 1) / Dt), 0, i == Mathf.RoundToInt(touchesAt * steps)), 0f, default, Dt);
            }
            Stand(e, float.IsNaN(landAt) ? toZ : landAt, 1);
        }

        static void Stand(Episode e, float z, int steps, float speed = 5f)
        {
            for (int i = 0; i < steps; i++)
                e.Tick(new CarState(new Vector3(0f, CarSpec.RestHeight, z), Quaternion.identity, Vector3.forward * speed, Vector3.zero, 4), 0f, default, Dt);
        }

        Episode Rolling(Arena arena)
        {
            var e = new Episode(arena, RewardWeights.Parse("{\"success\": 1, \"roll\": 0.5}"));
            e.Begin(EpisodeSetup.OnFloor(new Vector2(0f, -20f), 0f, new Vector2(0f, 20f)), car);
            return e;
        }

        [Test]
        public void ARollIsPaidOnceWhenTheCarStandsBehindTheWall()
        {
            Episode e = Rolling(Arena);
            float Roll() => e.Rewards.Total(RewardTerm.Roll);
            Fly(e, -15f, -8f, 1f);
            Assert.AreEqual(0f, Roll(), "in front of the wall it is only a hop");
            for (int i = 0; i <= 50; i++)
                e.Tick(new CarState(new Vector3(0f, 6f, Mathf.Lerp(-5f, 5f, i / 50f)), Quaternion.Euler(0f, 0f, 360f * i / 50f), Vector3.forward * 5f, new Vector3(0f, 0f, Turn / 51f / Dt), 0), 0f, default, Dt);
            Assert.AreEqual(0f, Roll(), "still in the air");
            Stand(e, 5f, 1);
            Assert.AreEqual(0.5f, Roll(), 1e-3f);
            Assert.AreEqual(1f, e.Rolled, 1e-3f);
            Fly(e, 6f, 8f, 2f);
            Fly(e, -5f, 8f, 3f);
            Assert.AreEqual(0.5f, Roll(), 1e-3f, "never more than one turn, never twice");
        }

        [Test]
        public void HalfAWobbleIsNoRollAndEitherSideCounts()
        {
            Episode e = Rolling(Arena);
            Fly(e, -5f, 5f, 0.05f);
            Assert.AreEqual(0.025f, e.Rewards.Total(RewardTerm.Roll), 1e-3f);
            Assert.Less(e.Rolled, Episode.FullRoll);
            Fly(e, -5f, 5f, -0.95f);
            Assert.GreaterOrEqual(e.Rolled, Episode.FullRoll, "to the left, and 18 degrees short of level when the wheels touch");
        }

        [Test]
        public void ARollInWhichTheBodyTouchesTheWallOrTheGroundDoesNotCount([Values(0.2f, 0.5f, 0.8f)] float touchesAt)
        {
            Episode e = Rolling(Arena);
            Fly(e, -5f, 5f, 1f, touchesAt: touchesAt);
            Assert.Less(e.Rolled, Episode.FullRoll);
            Assert.AreEqual(1f - touchesAt, e.Rolled, 0.03f, "only what came after it");
            Fly(e, -5f, 5f, 1f);
            Assert.GreaterOrEqual(e.Rolled, Episode.FullRoll);
        }

        [Test]
        public void WithTheRollParkingCountsOnlyAfterAFullOne([Values(false, true)] bool roll)
        {
            var arena = new Arena(new LevelRoll());
            Episode e = Rolling(arena);
            Fly(e, -5f, 5f, roll ? 1f : 0f, landAt: 20f);
            Stand(e, 20f, 49, 0f);
            Assert.AreEqual(Outcome.Running, e.Outcome);
            Stand(e, 20f, 2, 0f);
            Assert.AreEqual(roll ? Outcome.Success : Outcome.Running, e.Outcome);
            arena.Destroy();
            Episode plain = Rolling(Arena);
            Fly(plain, -5f, 5f, 0f, landAt: 20f);
            Stand(plain, 20f, 51, 0f);
            Assert.AreEqual(Outcome.Success, plain.Outcome, "Wall asks for no roll");
        }

        [Test]
        public void ACarCanSeeWhetherItsRollStillLiesAhead()
        {
            var arena = new Arena(new LevelRoll());
            Episode e = Rolling(arena);
            void Turned(float degrees, float by) => e.Tick(new CarState(new Vector3(0f, 6f, -5f + degrees / 40f), Quaternion.Euler(0f, 0f, degrees), Vector3.forward * 5f,
                new Vector3(0f, 0f, by * Mathf.Deg2Rad / Dt), 0), 0f, default, Dt);
            Assert.AreEqual(Vector3.zero, e.RoofTowards, "on the floor before the jump");
            for (int degrees = 10; degrees <= 360; degrees += 10)
            {
                Turned(degrees, 10f);
                if (degrees != 180) Assert.AreEqual(degrees < 180 ? Vector3.zero : Vector3.up, e.RoofTowards, $"turned over by {degrees} degrees");
            }
            Stand(e, 5f, 1);
            Assert.AreEqual(Vector3.up, e.RoofTowards, "landed after a full roll");
            Fly(e, 6f, 8f, 0f);
            Assert.AreEqual(Vector3.up, e.RoofTowards, "one roll is enough");

            e = Rolling(arena);
            Fly(e, -5f, 5f, 0f);
            Assert.AreEqual(Vector3.zero, e.RoofTowards, "flew over the wall without a roll: still to be done");
            for (int degrees = 10; degrees <= 200; degrees += 10) Turned(degrees, 10f);
            for (int degrees = 190; degrees >= 0; degrees -= 10) Turned(degrees, -10f);
            Assert.AreEqual(Vector3.zero, e.RoofTowards, "went over and came back the same way");
            arena.Destroy();

            Episode plain = Rolling(Arena);
            Assert.AreEqual(Vector3.up, plain.RoofTowards, "Wall asks for no roll");
        }

        [Test]
        public void APracticeStartKeepsTheRollItHasDone([Values(false, true)] bool inTheAir)
        {
            var arena = new Arena(new LevelRoll());
            var e = new Episode(arena, RewardWeights.Parse("{\"success\": 1, \"roll\": 0.5}"));
            EpisodeSetup setup = EpisodeSetup.OnFloor(new Vector2(0f, inTheAir ? 5f : 20f), 0f, new Vector2(0f, 20f));
            if (inTheAir) setup.Position.y += 3f;
            (setup.Practice, setup.WholeWay, setup.Rolled) = (true, 40f, Turn);
            e.Begin(setup, car);
            Assert.AreEqual(Vector3.up, e.RoofTowards, "and the car can see it");
            Stand(e, 20f, 51, 0f);
            Assert.AreEqual(Outcome.Success, e.Outcome);
            Assert.AreEqual(inTheAir ? 0.5f : 0f, e.Rewards.Total(RewardTerm.Roll), 1e-3f, "landing is still to be done, or was done before");
            arena.Destroy();
        }
    }
}
