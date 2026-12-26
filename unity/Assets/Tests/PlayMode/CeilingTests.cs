using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>What the ceiling adds to the rewards, using made-up car states so each rule is tested alone.</summary>
    public sealed class CeilingTests : PhysicsRig
    {
        protected override Level Level => new LevelCeiling();

        const float Hanging = LevelCeiling.Height - CarSpec.RestHeight;
        static readonly RewardWeights Weights = RewardWeights.Parse("{\"success\": 1, \"progress\": 0.4, \"align\": 0.2, \"contact\": 0.1}");
        static readonly Goal[] Goals = { LevelCeiling.Marker(0f, 0f), EpisodeSetup.FloorGoal(0f, 20f) };

        RocketCar car;
        Episode episode;

        [SetUp]
        public void Begin()
        {
            car = AddParkedCar(0f, -15f);
            episode = new Episode(Arena, Weights);
            episode.Begin(EpisodeSetup.OnFloor(new Vector2(0f, -15f), 0f, Goals), car);
        }

        Outcome Tick(float z, float height, float rolled, int wheels = 0) => episode.Tick(
            new CarState(new Vector3(0f, height, z), Quaternion.Euler(0f, 0f, rolled), Vector3.forward * 3f, Vector3.zero, wheels), 0f, default, Dt);

        float Align => episode.Rewards.Total(RewardTerm.Align);
        float Contact => episode.Rewards.Total(RewardTerm.Contact);

        void HoldOn(float z, float seconds, int wheels = 4) { for (int i = 0; i < Mathf.RoundToInt(seconds / Dt); i++) Tick(z, Hanging, 180f, wheels); }

        /// <summary>The first brain that passed the level flew straight to the marker, tapped the ceiling for a quarter of a second and fell off again. The task is to stick to it and to drive.</summary>
        [Test]
        public void TheMarkerCountsOnlyAfterASecondOnTheCeilingWithoutABreak()
        {
            HoldOn(-1f, 0.9f);
            Assert.AreEqual(0, episode.Stage, "at the marker, but not long enough");
            Tick(-1f, Hanging, 180f, 2);
            HoldOn(-1f, 0.9f);
            Assert.AreEqual(0, episode.Stage, "a break starts the second again");
            Tick(-1f, Hanging - 1f, 180f);
            HoldOn(-6f, 2f, wheels: 3);
            Assert.AreEqual(0, episode.Stage, "long enough, but not at the marker");
            Tick(-1.5f, Hanging, 180f, 3);
            Assert.AreEqual(1, episode.Stage, "it held on, and has driven there");
        }

        [Test]
        public void HoveringBelowTheCeilingTheWrongWayRoundEarnsNothing()
        {
            foreach (float height in new[] { 1f, 6f, 9f, 11f }) Tick(-10f, height, 0f);
            Assert.AreEqual(0f, Align, 1e-5f);
            Tick(-10f, Hanging - Episode.NearSurface, 180f);
            Assert.AreEqual(0f, Align, 1e-5f, "too far below it");
            Tick(-10f, CarSpec.RestHeight, 0f, 4);
            Assert.AreEqual(0f, Contact, "wheels on the floor are not wheels on the ceiling");
        }

        [Test]
        public void TurningOverCloseToTheCeilingIsPaidOnceAndGivenBack()
        {
            Tick(-10f, Hanging - 2f, 90f);
            Assert.AreEqual(0.2f * 0.5f * 0.5f, Align, 1e-4f, "half way up, on its side");
            Tick(-10f, Hanging, 180f, 4);
            Assert.AreEqual((0.2f, 0.1f), (Align, Contact));
            for (int hop = 0; hop < 20; hop++)
            {
                Tick(-10f, Hanging - 1f, 150f);
                Tick(-10f, Hanging, 180f, 4);
            }
            Assert.AreEqual(0.2f, Align, 1e-4f, "hopping earns nothing more");
            Assert.AreEqual(0.1f, Contact, 1e-4f);
            Tick(-10f, Hanging, 180f, 2);
            Assert.AreEqual(0.05f, Contact, 1e-4f, "two wheels, half of it");
            Tick(-10f, 5f, 180f);
            Assert.AreEqual(0f, Align, 1e-4f, "let go before the marker");
            Assert.AreEqual(0f, Contact, 1e-4f);
        }

        [Test]
        public void LettingGoAfterTheMarkerCostsNothing()
        {
            Assert.AreEqual(Vector3.down, episode.RoofTowards);
            HoldOn(-5f, 1f);
            Tick(-1f, Hanging, 180f, 4);
            Assert.AreEqual(1, episode.Stage);
            Assert.AreEqual(Vector3.up, episode.RoofTowards);
            Assert.AreEqual(0.2f, episode.Rewards.Total(RewardTerm.Progress), 0.02f, "each of the two goals is worth half of it");
            Tick(0f, Hanging, 180f, 4);
            Tick(1f, Hanging - 2f, 90f);
            Tick(2f, 1f, 0f);
            Assert.AreEqual((0.2f, 0.1f), (Align, Contact));
        }

        [Test]
        public void WhatAPracticeStartIsGivenIsNotPaid([Values(0, 1)] int reached)
        {
            EpisodeSetup setup = EpisodeSetup.OnFloor(new Vector2(0f, -5f), 0f, Goals);
            (setup.Position.y, setup.Rotation) = (Hanging, Quaternion.Euler(0f, 0f, 180f));
            (setup.Practice, setup.Reached, setup.Rolled, setup.WholeWay) = (true, reached, Mathf.PI, setup.WholeWayTo(reached));
            episode.Begin(setup, car);
            Assert.AreEqual((reached, reached == 0 ? Vector3.down : Vector3.up), (episode.Stage, episode.RoofTowards));
            Tick(-5f, Hanging, 180f, 4);
            Assert.AreEqual(0f, Align, 1e-4f);
            Assert.AreEqual(0f, Contact, 1e-4f);
            Tick(-5f, 5f, 180f);
            Assert.AreEqual(reached == 0 ? -0.2f : 0f, Align, 1e-4f, "but letting go too early costs it");
        }
    }
}
