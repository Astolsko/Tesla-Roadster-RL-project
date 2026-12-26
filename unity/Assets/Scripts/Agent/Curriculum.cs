using System.Collections.Generic;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Makes the level harder while the cars succeed and easier while they fail. ML-Agents has a curriculum of its own,
    /// but it can only look at reward or training progress, not at how often the cars succeed.
    /// </summary>
    public sealed class Curriculum
    {
        public const int Window = 200;              // episodes
        public const float RaiseAbove = 0.8f, LowerBelow = 0.4f, Step = 0.1f;

        readonly Queue<bool> recent = new();
        int successes;

        public float Difficulty { get; private set; }

        public Curriculum(float start) => Difficulty = start;

        /// <summary>Returns true if the difficulty changed. A change starts a new window, so one lucky streak counts once.</summary>
        public bool Report(bool success)
        {
            recent.Enqueue(success);
            if (success) successes++;
            if (recent.Count > Window && recent.Dequeue()) successes--;
            if (recent.Count < Window) return false;

            float rate = (float)successes / Window;
            // Counting in whole steps keeps the difficulty at exact tenths
            int step = Mathf.RoundToInt(Difficulty / Step) + (rate > RaiseAbove ? 1 : rate < LowerBelow ? -1 : 0);
            float next = Mathf.Clamp(step, 0, Mathf.RoundToInt(1f / Step)) * Step;
            if (Mathf.Approximately(next, Difficulty) || (rate >= LowerBelow && rate <= RaiseAbove)) return false;
            Difficulty = next;
            recent.Clear();
            successes = 0;
            return true;
        }
    }
}
