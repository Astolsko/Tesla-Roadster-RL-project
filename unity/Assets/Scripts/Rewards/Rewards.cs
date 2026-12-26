using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Centre comes on top of Success: all of it for parking in the middle of the goal, nothing for parking at its edge.
    /// Height, StartSide and Around belong to a wall across the platform: climbing in front of it (paid once, up to a metre above
    /// its top), every moment spent before it, and passing it beyond its ends. Roll is for turning over in the flight across it: up to
    /// one full turn, paid on a clean landing.
    /// Align and Contact belong to a goal that has to be touched on its surface, such as the marker on the ceiling (Align also to a gate that a car
    /// passes on its side): turning the roof where
    /// the goal wants it close to that surface, and standing on the surface with the wheels. Whoever leaves again before it has touched the
    /// goal gives both back, so neither can be earned twice. With several such goals on the way every one is worth its share.
    /// Through is for flying through an opening, once for each: with several of them on the way every one is worth its share. Scrape is for every
    /// second in which the body, not a wheel, touches anything, too gently for a crash.
    /// Checkpoint is for every obstacle that is done on a course of several, once for each, all of them together for all but the last one.
    /// Approach pays for getting closer and never charges for driving away, so it can be earned again and again. It is a
    /// mistake, kept for the experiment that shows what it does (graph ablation_reward). No level may use it.
    /// </summary>
    public enum RewardTerm { Success, Progress, Time, Fall, Crash, Flipped, Landing, Centre, Approach, Height, StartSide, Around, Roll, Align, Contact, Through, Scrape, Checkpoint }

    /// <summary>Weights for one level, read from configs/rewards/&lt;level&gt;.json and never hard-coded.</summary>
    public sealed class RewardWeights
    {
        public static readonly RewardTerm[] Terms = (RewardTerm[])Enum.GetValues(typeof(RewardTerm));
        readonly float[] weights = new float[Terms.Length];

        public float this[RewardTerm term] => weights[(int)term];

        public static readonly RewardWeights None = new();

        /// <summary>A misspelt or unknown name is an error: silently ignoring it would train on the wrong reward.</summary>
        public static RewardWeights Parse(string json)
        {
            var result = new RewardWeights();
            foreach ((string name, float weight) in JsonConvert.DeserializeObject<Dictionary<string, float>>(json))
            {
                int index = Array.FindIndex(Terms, t => t.ToString().ToLowerInvariant() == name);
                if (index < 0) throw new ArgumentException($"Unknown reward term '{name}'. Known: {string.Join(", ", Terms).ToLowerInvariant()}");
                result.weights[index] = weight;
            }
            return result;
        }

        /// <summary>Uses the given file, or the copy that was bundled with the app when it was built.</summary>
        public static RewardWeights Load(string levelId, string path = null)
        {
            path ??= Bundled(levelId);
            RewardWeights weights = Parse(File.ReadAllText(path));
            Debug.Log($"Reward weights from {path}: {weights}");
            return weights;
        }

        /// <summary>Levels that nobody trains on yet have no weights; they can still be played.</summary>
        public static RewardWeights LoadIfPresent(string levelId, string path) =>
            path != null || File.Exists(Bundled(levelId)) ? Load(levelId, path) : None;

        static string Bundled(string levelId) => Path.Combine(Application.streamingAssetsPath, "rewards", levelId + ".json");

        public override string ToString() => string.Join(", ", Terms.Select(t => $"{t.ToString().ToLowerInvariant()} {this[t]}"));
    }

    /// <summary>Adds up each reward term separately, so a graph can show which one is driving behaviour.</summary>
    public sealed class RewardLedger
    {
        readonly RewardWeights weights;
        readonly float[] totals = new float[RewardWeights.Terms.Length];
        float pending;

        public RewardLedger(RewardWeights weights) => this.weights = weights;

        public float Total(RewardTerm term) => totals[(int)term];
        public float Sum => totals.Sum();

        /// <summary>Amount is the unweighted quantity: 1 for an event, a fraction for a dense term.</summary>
        public void Add(RewardTerm term, float amount = 1f)
        {
            float reward = weights[term] * amount;
            totals[(int)term] += reward;
            pending += reward;
        }

        /// <summary>Reward earned since the last call.</summary>
        public float TakePending()
        {
            float reward = pending;
            pending = 0f;
            return reward;
        }

        public void Reset()
        {
            Array.Clear(totals, 0, totals.Length);
            pending = 0f;
        }
    }
}
