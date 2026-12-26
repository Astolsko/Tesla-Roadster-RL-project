using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using NUnit.Framework;
using Unity.MLAgents;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>Where the time of a training step goes. It prints and does not judge, because speed depends on what else the
    /// Mac is doing, so it only runs when asked for: scripts/unity_batch.sh unity speed --tests PlayMode -testFilter RocketCarRL.Tests.SpeedTests</summary>
    public sealed class SpeedTests
    {
        [Test, Explicit]
        public void TimeOfOneDecisionByPart()
        {
            const int cars = 50, decisions = 200;
            Physics.simulationMode = SimulationMode.Script;
            RocketCarAgent template = RocketCarAgent.Build();
            var simulation = new GameObject("Simulation").AddComponent<Simulation>();
            simulation.CarPrefab = template;
            simulation.Load(new EnvArgs { Cars = cars, Seed = 1, Rewards = Path.Combine(Application.dataPath, "..", "..", "configs", "rewards", "Drive.json") }, false);
            var time = new Dictionary<string, double>();
            void Measure(string part, Action work)
            {
                long start = Stopwatch.GetTimestamp();
                work();
                time[part] = time.GetValueOrDefault(part) + (Stopwatch.GetTimestamp() - start) * 1000.0 / Stopwatch.Frequency;
            }
            for (int i = 0; i < 30; i++) { simulation.StepOnce(0.02f); Physics.Simulate(0.02f); }    // let the compiler warm up
            for (int i = 0; i < 3 * decisions; i++)
            {
                Measure("whole step", () => simulation.StepOnce(0.02f));
                Measure("PhysX", () => Physics.Simulate(0.02f));
            }
            var fleet = (CarFleet)typeof(Simulation).GetField("fleet", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance).GetValue(simulation);
            var observation = new float[Observations.Size];
            for (int i = 0; i < decisions; i++)
            {
                for (int step = 0; step < 3; step++)
                {
                    Measure("  wheels", () => fleet.SenseWheels());
                    Measure("  forces", () => fleet.ApplyForces(0.02f));
                    Measure("  judging", () => { foreach (RocketCarAgent a in simulation.Agents) a.Episode.Tick(a.Car.State, 0f, a.Car.Command, 1e-6f); });
                }
                Measure("  rays", () => simulation.Rays.CastAll());
                Measure("  observations", () => { foreach (RocketCarAgent a in simulation.Agents) a.Observe(observation); });
                Measure("  ML-Agents", () => { foreach (RocketCarAgent a in simulation.Agents) a.RequestDecision(); Academy.Instance.EnvironmentStep(); });
            }
            TestContext.WriteLine($"MEASURED ms for one decision of {cars} cars: " + string.Join(", ", time.Select(t => $"{t.Key.Trim()} {t.Value / decisions:0.00}")));
            simulation.Unload();
            UnityEngine.Object.DestroyImmediate(simulation.gameObject);
            UnityEngine.Object.DestroyImmediate(template.gameObject);
            Academy.Instance.Dispose();
            Physics.simulationMode = SimulationMode.FixedUpdate;
        }
    }
}
