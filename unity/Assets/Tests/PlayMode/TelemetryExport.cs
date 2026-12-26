using System.IO;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>Writes one flight of each manoeuvre to logs/telemetry_*.csv, for looking at by eye.</summary>
    public sealed class TelemetryExport : PhysicsRig
    {
        protected override Level Level => new ProvingGround();

        [Test]
        public void Write([Values("hover", "wall", "roll", "ceiling")] string id)
        {
            RocketCar car = AddParkedCar();
            string path = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "logs", $"telemetry_{id}.csv"));
            using var file = new StreamWriter(path);
            Manoeuvre m = ManoeuvreRunner.Fly(id, 1, car, Fleet, Dt, 3, file);
            TestContext.WriteLine($"MANOEUVRE {id}: {(m.Passed ? "passed" : m.Failure)} at {m.Elapsed:0.0} s, {path}");
        }
    }
}
