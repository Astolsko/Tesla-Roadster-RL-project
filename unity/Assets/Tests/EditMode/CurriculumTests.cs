using NUnit.Framework;

namespace RocketCarRL.Tests
{
    /// <summary>Adaptive difficulty: harder above 80% success over 200 episodes, easier below 40%.</summary>
    public sealed class CurriculumTests
    {
        /// <summary>Reports episodes with an evenly spread success rate. Returns how many reports changed the difficulty.</summary>
        static int Report(Curriculum curriculum, int episodes, float rate)
        {
            int changes = 0;
            for (int i = 0; i < episodes; i++)
                if (curriculum.Report((int)((i + 1) * rate) > (int)(i * rate))) changes++;
            return changes;
        }

        [Test]
        public void RisesAboveEightyPercentAndFallsBelowForty()
        {
            Assert.AreEqual((200, 0.8f, 0.4f), (Curriculum.Window, Curriculum.RaiseAbove, Curriculum.LowerBelow));
            var c = new Curriculum(0.3f);
            Assert.AreEqual(0, Report(c, 199, 1f), "not before the window is full");
            Assert.IsTrue(c.Report(true));
            Assert.AreEqual(0.4f, c.Difficulty, 1e-6f);
            Assert.AreEqual(0, Report(c, 1000, 0.8f), "exactly 80% is not enough");
            Assert.AreEqual(0, Report(c, 1000, 0.4f), "exactly 40% is not too little");
            Assert.AreEqual(0.4f, c.Difficulty, 1e-6f);
            Assert.AreEqual(1, Report(c, 200, 0f));
            Assert.AreEqual(0.3f, c.Difficulty, 1e-6f);
        }

        [Test]
        public void EachStepNeedsItsOwnWindowAndStopsAtTheEnds()
        {
            var c = new Curriculum(0f);
            Assert.AreEqual(3, Report(c, 600, 1f));
            Assert.AreEqual(0.3f, c.Difficulty, 1e-6f);
            Report(c, 5000, 1f);
            Assert.AreEqual(1f, c.Difficulty);
            Assert.AreEqual(0, Report(c, 1000, 1f));
            Report(c, 5000, 0f);
            Assert.AreEqual(0f, c.Difficulty);
        }
    }
}
