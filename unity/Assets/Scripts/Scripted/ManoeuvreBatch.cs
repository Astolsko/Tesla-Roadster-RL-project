using System;
using System.Globalization;
using System.IO;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// The app's command-line check: flies manoeuvres from many random starts as fast as possible and writes one
    /// row per flight. The first flight of each also gets full telemetry and, if asked for, a film.
    /// </summary>
    public static class ManoeuvreBatch
    {
        public static bool Run(EnvArgs args, Simulation simulation, ViewCamera chase)
        {
            Physics.simulationMode = SimulationMode.Script;
            Layers.ApplyCollisionMatrix();
            bool filming = args.Record != null;
            if (filming && chase == null) throw new ArgumentException("--record needs graphics: do not use -nographics");

            _ = new Arena(new ProvingGround(), Vector3.zero, chase != null ? simulation.Materials : null);
            RocketCarAgent agent = UnityEngine.Object.Instantiate(simulation.CarPrefab);
            RocketCar car = agent.GetComponent<RocketCar>();
            UnityEngine.Object.DestroyImmediate(agent);   // a script flies this one; ML-Agents is not involved
            car.gameObject.SetActive(true);
            CarVisuals visuals = car.GetComponentInChildren<CarVisuals>();
            using var fleet = new CarFleet();
            fleet.Add(car);

            string folder = args.Out ?? ".";
            Directory.CreateDirectory(folder);
            using var summary = new StreamWriter(Path.Combine(folder, "manoeuvres.csv"));
            summary.WriteLine("manoeuvre,seed,passed,seconds,failure");

            float dt = 1f / args.PhysicsHz;
            int failures = 0;
            foreach (string id in args.Manoeuvre == "all" ? Manoeuvre.Ids : new[] { args.Manoeuvre })
            {
                int passed = 0;
                for (uint seed = 1; seed <= args.Starts; seed++)
                {
                    using StreamWriter telemetry = seed == 1 ? new StreamWriter(Path.Combine(folder, $"telemetry_{id}.csv")) : null;
                    using FrameRecorder film = filming && seed == 1
                        ? new FrameRecorder(chase.GetComponent<Camera>(), Path.Combine(args.Record, id)) : null;
                    int steps = 0;
                    void AfterStep(Manoeuvre flight)
                    {
                        if (steps == 0)
                        {
                            chase.Show(CameraView.Chase, ViewCamera.ThreeQuarter);
                            chase.Follow(car.transform);
                        }
                        simulation.GoalMarker.Show(flight.VisibleGoal);
                        visuals.Refresh(dt);
                        if (steps > 0) chase.Advance(dt);
                        if (++steps % (args.PhysicsHz / args.Fps) == 0) film.Capture();
                    }

                    Manoeuvre m = ManoeuvreRunner.Fly(id, seed, car, fleet, dt, args.DecisionPeriod, telemetry, film != null ? AfterStep : null);
                    if (m.Passed) passed++; else failures++;
                    summary.WriteLine(string.Join(",", id, seed, m.Passed ? 1 : 0,
                        m.Elapsed.ToString("0.00", CultureInfo.InvariantCulture), m.Failure));
                }
                Debug.Log($"MANOEUVRE {id}: {passed}/{args.Starts} passed");
            }
            return failures == 0;
        }
    }
}
