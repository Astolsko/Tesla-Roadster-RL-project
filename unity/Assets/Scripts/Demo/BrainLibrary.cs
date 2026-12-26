using System;
using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>One saved state of a brain, and how much training it had had by then.</summary>
    public sealed class BrainInfo
    {
        [JsonProperty("file")] public string File;
        [JsonProperty("steps")] public long Steps;
        [JsonProperty("minutes")] public float Minutes;
    }

    /// <summary>
    /// The brains that can be shown on one level, from youngest to oldest. They are listed in brains.json, which the
    /// training script extends whenever a new checkpoint is ready, so a crowd can be watched while it is still learning.
    /// </summary>
    public sealed class BrainLibrary : IDisposable
    {
        sealed class Index
        {
            [JsonProperty("run")] public string Run;
            [JsonProperty("starts_from")] public string StartsFrom;     // the level whose brain the run began with, or "all levels", if it did not begin with a new one
            [JsonProperty("brains")] public List<BrainInfo> Brains = new();
        }

        readonly string folder;
        Index index = new();
        DateTime read;
        bool newestWanted = true;

        public Brain Brain { get; private set; }
        public BrainInfo Info { get; private set; }
        public string Run => index.Run;
        public int Count => index.Brains.Count;
        public int Number => index.Brains.IndexOf(Info) + 1;
        public string Age => Info.Steps > 0 ? $"after {(Info.Minutes < 1.5f ? $"{60f * Info.Minutes:0} seconds" : $"{Info.Minutes:0} minutes")} of training ({Info.Steps / 1e6:0.0} million steps)"
            : index.StartsFrom == null ? "untrained" : $"{index.StartsFrom}{(index.StartsFrom.EndsWith("s") ? "'" : "'s")} brain before training";

        /// <summary>Uses the given folder, or the brains that came with the app.</summary>
        public BrainLibrary(string level, string folder = null)
        {
            this.folder = folder ?? Path.Combine(Application.streamingAssetsPath, "brains", level);
            Refresh();
        }

        /// <summary>Looks for new brains. Moves on to the newest unless an older one was chosen. Returns true if the brain changed.</summary>
        public bool Refresh()
        {
            string path = Path.Combine(folder, "brains.json");
            if (!File.Exists(path) || File.GetLastWriteTimeUtc(path) == read) return false;
            read = File.GetLastWriteTimeUtc(path);
            index = JsonConvert.DeserializeObject<Index>(File.ReadAllText(path));
            return newestWanted && Count > 0 && Take(Count - 1);
        }

        public bool Step(int by)
        {
            if (Count == 0) return false;
            int next = Mathf.Clamp(Number - 1 + by, 0, Count - 1);
            newestWanted = next == Count - 1;
            return Take(next);
        }

        bool Take(int i)
        {
            BrainInfo info = index.Brains[i];
            if (Info != null && info.File == Info.File) { Info = info; return false; }
            Brain next = Brain.Load(Path.Combine(folder, info.File));
            Brain?.Dispose();
            (Brain, Info) = (next, info);
            return true;
        }

        public void Dispose() => Brain?.Dispose();
    }
}
