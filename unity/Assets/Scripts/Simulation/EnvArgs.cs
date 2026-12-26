using System;
using System.Globalization;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Settings from the command line, which is where mlagents-learn puts everything after --env-args.
    /// An unknown --option stops the app: a typo must not silently train with the default.
    /// </summary>
    public sealed class EnvArgs
    {
        /// <summary>Seeds from here on are for evaluation. Their starts are never used in training.</summary>
        public const uint FirstEvaluationSeed = 2_000_000_000;

        public string Level = LevelDrive.LevelId;       // or several, separated by commas: they are dealt out to the cars in turn
        public int Cars = 1;
        public int PhysicsHz = 50;
        public int DecisionPeriod = 3;      // physics steps per decision
        public uint? Seed;                  // of the episode starts; by default each training process gets its own
        public float Difficulty = 1f;       // 0 easy to 1 hardest
        public bool Adapt;                  // start at that difficulty, then follow the success rate
        public float Practice;              // share of the episodes that start further on; for training only
        public float Patience;              // seconds after which an episode without any progress is cut off; for training only, 0 for never
        public string Rewards;              // path to a weights file, or to a folder with one for each level; null uses the copies inside the app

        // Evaluation. With practice starts and a seed of training it is only a diagnosis: from where on the way does the car manage?
        public string EpisodeLog;           // CSV file, one row per episode; each car stops after its share of them
        public int Episodes = 100;
        public string TraceLog;             // CSV file with the full path of the first few episodes
        public int Traces = 50;

        // Scripted flights
        public string Manoeuvre;            // hover, wall, roll, ceiling, or all
        public int Starts = 1;
        public string Out;                  // folder for telemetry
        public string Record;               // folder for video frames
        public int Fps = 50;                // must divide the physics rate

        // The playable window
        public string Watch;                // open with a demonstration of this manoeuvre
        public string Brains;               // folder of trained brains to show; new ones are picked up as they appear
        public bool Crowd;                  // open with many cars driven by the newest brain
        public int CrowdSize;               // cars in it; 0 for the usual number
        public bool Chase;                  // open with a trained car that follows the mouse
        public Vector2? Pointer;            // where the mouse is, as shares of the window from its bottom left corner; for checks without a hand
        public bool Overlay;                // open with the rays, inputs and outputs of the car showing
        public string View;                 // open with this camera view, or "Still": beside the way, seeing all of it
        public int Width = 1280;            // of pictures and films, in pixels; their height is 9/16 of it
        public string Screenshot;           // save a picture of the window here, then quit
        public float After = 3f;            // seconds before the picture, or the length of a film
        public bool Panels = true;          // text on the screen
        public int Waves;                   // of a crowd; 0 for no end

        public static EnvArgs Parse(string[] args)
        {
            var result = new EnvArgs();
            for (int i = 0; i < args.Length; i++)
            {
                string option = args[i];
                if (!option.StartsWith("--") || option.StartsWith("--mlagents")) continue;
                string Next() => ++i < args.Length ? args[i] : throw new ArgumentException($"{option} needs a value");
                float Number() => float.Parse(Next(), CultureInfo.InvariantCulture);
                switch (option)
                {
                    case "--level": result.Level = Next(); break;
                    case "--cars": result.Cars = (int)Number(); break;
                    case "--physics-hz": result.PhysicsHz = (int)Number(); break;
                    case "--decision-period": result.DecisionPeriod = (int)Number(); break;
                    case "--env-seed": result.Seed = uint.Parse(Next(), CultureInfo.InvariantCulture); break;
                    case "--difficulty": result.Difficulty = Number(); break;
                    case "--adapt": result.Adapt = Number() != 0f; break;
                    case "--practice": result.Practice = Number(); break;
                    case "--patience": result.Patience = Number(); break;
                    case "--rewards": result.Rewards = Next(); break;
                    case "--episode-log": result.EpisodeLog = Next(); break;
                    case "--episodes": result.Episodes = (int)Number(); break;
                    case "--trace-log": result.TraceLog = Next(); break;
                    case "--traces": result.Traces = (int)Number(); break;
                    case "--manoeuvre": result.Manoeuvre = Next(); break;
                    case "--starts": result.Starts = (int)Number(); break;
                    case "--out": result.Out = Next(); break;
                    case "--record": result.Record = Next(); break;
                    case "--fps": result.Fps = (int)Number(); break;
                    case "--watch": result.Watch = Next(); break;
                    case "--brains": result.Brains = Next(); break;
                    case "--crowd": result.Crowd = Number() != 0f; break;
                    case "--crowd-size": result.CrowdSize = (int)Number(); break;
                    case "--chase": result.Chase = Number() != 0f; break;
                    case "--pointer": result.Pointer = new Vector2(Number(), Number()); break;
                    case "--overlay": result.Overlay = Number() != 0f; break;
                    case "--view": result.View = Next(); break;
                    case "--width": result.Width = (int)Number(); break;
                    case "--screenshot": result.Screenshot = Next(); break;
                    case "--after": result.After = Number(); break;
                    case "--panels": result.Panels = Number() != 0f; break;
                    case "--waves": result.Waves = (int)Number(); break;
                    default: throw new ArgumentException($"Unknown option {option}");
                }
            }
            if (result.Cars < 1 || result.PhysicsHz < 10 || result.DecisionPeriod < 1 || result.Difficulty is < 0f or > 1f || result.Practice is < 0f or > 1f)
                throw new ArgumentException("--cars and --decision-period must be at least 1, --physics-hz at least 10, --difficulty and --practice 0 to 1");
            if (result.Fps < 1 || result.PhysicsHz % result.Fps != 0)
                throw new ArgumentException($"--fps must divide the physics rate of {result.PhysicsHz} Hz");
            if (result.EpisodeLog != null && (result.Episodes < result.Cars || result.Adapt || result.Patience > 0f))
                throw new ArgumentException("an evaluation needs at least one episode per car, a fixed difficulty and all the time there is");
            if (result.Cars < result.Level.Split(',').Length) throw new ArgumentException("every level needs at least one car");
            if (result.EpisodeLog != null && result.Practice > 0f && (result.Seed ?? FirstEvaluationSeed) >= FirstEvaluationSeed)
                throw new ArgumentException("an evaluation has no practice starts; to look at some, give a seed of training");
            return result;
        }

        /// <summary>A test on starts that training never uses. A log of practice drives is not one.</summary>
        public bool Evaluating => EpisodeLog != null && Practice == 0f;
    }
}
