using System;
using Unity.MLAgents;
using UnityEngine;
using UnityEngine.Rendering;

namespace RocketCarRL
{
    /// <summary>
    /// Decides what this launch is for. With a trainer connected it trains, with --manoeuvre it flies scripted
    /// checks and quits, and otherwise it is a game.
    /// </summary>
    public sealed class Bootstrap : MonoBehaviour
    {
        public Simulation Simulation;
        public PlaySession Play;
        public ViewCamera Camera;

        void Start()
        {
            try
            {
                Launch(EnvArgs.Parse(Environment.GetCommandLineArgs()));
            }
            catch (Exception e)
            {
                // Without this a bad option would leave a window open that does nothing, or a trainer waiting.
                Debug.LogException(e);
                Application.Quit(2);
            }
        }

        void Launch(EnvArgs args)
        {
            bool visible = SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null;
            if (args.Manoeuvre != null)
            {
                bool passed = ManoeuvreBatch.Run(args, Simulation, visible ? Camera : null);
                Application.Quit(passed ? 0 : 1);
                return;
            }

            if (!Academy.Instance.IsCommunicatorOn)
            {
                // On quitting, ML-Agents writes a profile into the .app. If the app was opened from Finder, macOS then
                // asks for access to the folder it is in, and the window hangs until someone answers. A game has no
                // use for the profile.
                Application.quitting -= Academy.Instance.Dispose;
                Play.Begin(args);
                return;
            }

            // The trainer gives every process its own seed, and ML-Agents has just put it into Unity's generator.
            args.Seed ??= (uint)UnityEngine.Random.Range(1, (int)EnvArgs.FirstEvaluationSeed);
            if (args.Evaluating != args.Seed >= EnvArgs.FirstEvaluationSeed)
                throw new ArgumentException($"seeds from {EnvArgs.FirstEvaluationSeed} are for evaluation, smaller ones for training");
            QualitySettings.vSyncCount = 0;
            Simulation.Load(args, visible);
            foreach (Lesson lesson in Simulation.Lessons)
                if (lesson.Weights == RewardWeights.None) throw new ArgumentException($"{lesson.Level.Id} has no reward weights: add configs/rewards/{lesson.Level.Id}.json");
            if (args.EpisodeLog == null)
                foreach (RocketCarAgent agent in Simulation.Agents) agent.Finished += a => TrainingStats.Report(Simulation, a);
            if (visible) Camera.Follow(Simulation.Lead.transform);
            Debug.Log($"{(args.Evaluating ? "Evaluating" : args.EpisodeLog != null ? "Looking at practice" : "Training")} on {args.Level}: {args.Cars} cars, difficulty {args.Difficulty}, episode seed {args.Seed}");
        }
    }
}
