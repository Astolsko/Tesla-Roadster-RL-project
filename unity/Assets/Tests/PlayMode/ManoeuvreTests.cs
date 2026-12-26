using System.Collections.Generic;
using System.Text;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>
    /// If a scripted pilot with the brain's own controls cannot do it, no amount of training will.
    /// Every manoeuvre must pass from every one of 20 random starts.
    /// </summary>
    public sealed class ManoeuvreTests : PhysicsRig
    {
        const int Starts = 20;
        protected override Level Level => new ProvingGround();

        [Test]
        public void SucceedsFromEveryStart([Values("hover", "wall", "roll", "ceiling")] string id)
        {
            RocketCar car = AddParkedCar();
            var report = new StringBuilder();
            int passed = 0;
            float time = 0f;
            for (uint seed = 1; seed <= Starts; seed++)
            {
                Manoeuvre m = ManoeuvreRunner.Fly(id, seed, car, Fleet, Dt);
                if (m.Passed) { passed++; time += m.Elapsed; }
                else report.AppendLine($"  seed {seed}: {m.Failure} at {m.Elapsed:0.0} s, phase {m.Phase}, {car.State.Position}");
            }
            TestContext.WriteLine($"MANOEUVRE {id}: {passed}/{Starts} passed, {(passed > 0 ? time / passed : 0f):0.0} s on average");
            Assert.AreEqual(Starts, passed, $"{id} failed:\n{report}");
        }
    }
}
