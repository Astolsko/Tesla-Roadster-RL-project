using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Many cars with one brain, all starting together and heading for the same goals. A car that makes it disappears in
    /// a flash, unless it is the only one; one that fails turns grey where it stopped. When all are done, or time is up,
    /// the next wave starts.
    /// </summary>
    public sealed class Crowd
    {
        public const int Usual = 60;       // cars
        const float Pause = 1.2f;          // s between waves
        const int Remembered = 5;          // waves in the running success rate

        readonly Simulation simulation;
        readonly CarVisuals[] looks;
        readonly Queue<(int reached, int cars)> history = new();
        float restingSince = -1f;

        public int LastWave;               // 0: they go on for ever

        public int Wave { get; private set; } = 1;
        public int Reached { get; private set; }
        public int Failed { get; private set; }

        /// <summary>How many cars have got past each goal in this wave.</summary>
        public readonly int[] Passed;
        public int Cars => looks.Length;

        public Crowd(Simulation simulation)
        {
            this.simulation = simulation;
            simulation.Rests = _ => true;
            looks = simulation.Agents.Select(a => a.GetComponentInChildren<CarVisuals>()).ToArray();
            Passed = new int[simulation.Lead.Episode.Stages];
            for (int i = 0; i < looks.Length; i++)
            {
                looks[i].Repaint(simulation.Materials.CrowdPaints[i % simulation.Materials.CrowdPaints.Length]);
                simulation.Agents[i].Finished += Count;
            }
        }

        void Count(RocketCarAgent agent)
        {
            if (agent.Episode.Outcome == Outcome.Success)
            {
                Reached++;
                if (looks.Length > 1) looks[agent.Slot].Vanish();
            }
            else
            {
                Failed++;
                looks[agent.Slot].Fade();
            }
        }

        /// <summary>Success rate over the last few finished waves, or null before the first is done.</summary>
        public float? Rate => history.Count == 0 ? null : (float)history.Sum(h => h.reached) / history.Sum(h => h.cars);
        public int RatedCars => history.Sum(h => h.cars);

        /// <summary>The car that has got furthest and is still going.</summary>
        public RocketCarAgent Leader => simulation.Agents.Where(a => !a.Resting)
            .OrderByDescending(a => a.Episode.Stage).ThenBy(a => Vector3.Distance(a.Car.Body.position, a.Episode.Goal.TargetFrom(a.Car.Body.position))).FirstOrDefault();

        /// <summary>Call once per picture. Returns true when a new wave has just started.</summary>
        public bool Advance(float time)
        {
            for (int i = 0; i < Passed.Length; i++) Passed[i] = simulation.Agents.Count(a => a.Episode.Stage > i);
            if (simulation.Agents.Any(a => !a.Resting))
            {
                restingSince = -1f;
                return false;
            }
            if (Wave == LastWave) return false;
            if (restingSince < 0f) restingSince = time;
            if (time < restingSince + Pause) return false;
            history.Enqueue((Reached, simulation.Agents.Count));
            if (history.Count > Remembered) history.Dequeue();
            Restart();
            return true;
        }

        void Restart()
        {
            Wave++;
            Reached = Failed = 0;
            restingSince = -1f;
            simulation.StartWave();
            foreach (CarVisuals look in looks) look.Restore();
        }

        /// <summary>A different brain: start again and forget the old results.</summary>
        public void Reset()
        {
            history.Clear();
            Restart();
            Wave = 1;
        }
    }
}
