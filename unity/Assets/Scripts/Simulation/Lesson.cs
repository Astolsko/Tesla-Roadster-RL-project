using System;
using System.IO;
using System.Linq;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// One level as it is practised in a simulation: its arenas, what it pays, and how hard it is at the moment. Several levels can be practised side by side,
    /// each by cars of its own.
    /// </summary>
    public sealed class Lesson
    {
        public readonly Level Level;
        public readonly RewardWeights Weights;
        public readonly Curriculum Curriculum;      // null if the difficulty stays as it is
        public readonly Arena[] Arenas;             // one for all its cars, or one for each of them where something moves
        readonly float difficulty;

        public float Difficulty => Curriculum?.Difficulty ?? difficulty;

        /// <summary>Its arenas are built side by side. The first one stands at x = from; beyond x = to there is room for the next lesson.</summary>
        public Lesson(Level level, EnvArgs args, int arenas, MaterialSet materials, float from, out float to)
        {
            if (args.Practice > 0f && !level.HasPractice) throw new ArgumentException($"{level.Id} has no practice starts");
            Level = level;
            difficulty = args.Difficulty;
            Curriculum = args.Adapt ? new Curriculum(args.Difficulty) : null;
            // Weights for several levels lie in a folder, one file for each
            Weights = RewardWeights.LoadIfPresent(level.Id, Directory.Exists(args.Rewards) ? Path.Combine(args.Rewards, level.Id + ".json") : args.Rewards);
            Vector2 room = Room(level);
            int across = Mathf.CeilToInt(Mathf.Sqrt(arenas * room.y / room.x));     // about as wide as it is long
            Arenas = Enumerable.Range(0, arenas).Select(i => new Arena(level, new Vector3(from + i % across * room.x, 0f, i / across * room.y), materials, Difficulty)).ToArray();
            to = from + (Mathf.Min(across, arenas) - 0.5f) * room.x;
        }

        /// <summary>What an arena takes up, in m along x and z: far enough from the next one for none of a car's rays to see it.</summary>
        public static Vector2 Room(Level level) => 2f * (level.PlatformHalfSize + Level.Overhang * Vector2.one) + SensorRays.Range * Vector2.one;

        /// <summary>Called after every episode that counts. In a shared arena the obstacles change at once, on a road of its own when the next car starts there.</summary>
        public void Report(bool success)
        {
            if (Curriculum != null && Curriculum.Report(success) && !Level.HasTraffic) Arenas[0].SetDifficulty(Difficulty);
        }
    }
}
