using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Unity.MLAgents;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// For evaluation: one CSV row per finished episode, and the full path of the first few. Every car plays the same
    /// number of episodes; otherwise quick failures would be counted more often than slow successes.
    /// </summary>
    public sealed class EpisodeLog : IDisposable
    {
        readonly Simulation simulation;
        readonly StreamWriter episodes, traces;
        readonly int total, traced;
        readonly int[] played;

        public EpisodeLog(Simulation simulation, string episodesPath, string tracesPath, int total, int traced)
        {
            this.simulation = simulation;
            this.total = total;
            this.traced = tracesPath == null ? 0 : traced;
            played = new int[simulation.Agents.Count];
            episodes = new StreamWriter(episodesPath);
            episodes.WriteLine("episode,env_seed,level,difficulty,start_x,start_y,start_z,start_heading,goal_x,goal_y,goal_z,goal_distance,"
                + "practice,start_stage,start_rolled,traffic_time,outcome,time,stage,stages,past_wall,rolled,path_length,max_height,air_time,landing_speed,landing_tilt,arrival_speed,final_x,final_y,final_z,position_error,fuel,"
                + string.Join(",", RewardWeights.Terms.Select(t => "reward_" + t.ToString().ToLowerInvariant())) + ",reward");
            if (this.traced > 0)
            {
                traces = new StreamWriter(tracesPath);
                traces.WriteLine("episode,time,x,y,z,speed,vertical_speed,up_y,roll,pitch,heading,wheels,goal_distance,"
                    + "throttle,steer,front_left,front_right,rear_left,rear_right,main,yaw,reward");
            }
            simulation.Rests = agent => ++played[agent.Slot] >= Quota(agent.Slot);
            foreach (RocketCarAgent agent in simulation.Agents) agent.Finished += Write;
        }

        int Quota(int slot) => total / played.Length + (slot < total % played.Length ? 1 : 0);

        int Number(RocketCarAgent agent) => played[agent.Slot] * played.Length + agent.Slot;

        void Write(RocketCarAgent agent)
        {
            Episode e = agent.Episode;
            EpisodeFacts f = e.Facts;
            Vector3 start = f.Start - agent.Arena.Origin, goal = f.FinalGoal.Point - agent.Arena.Origin, end = f.Last.Position - agent.Arena.Origin;
            Trace(agent);
            episodes.WriteLine(string.Join(",", Number(agent), simulation.Args.Seed, agent.Arena.Level.Id, F(simulation.LessonOf(agent.Slot).Difficulty),
                F(start.x), F(start.y), F(start.z), F(f.StartHeading), F(goal.x), F(goal.y), F(goal.z), F(Vector3.Distance(f.Start, f.FinalGoal.CarTarget)),
                e.Practice ? 1 : 0, e.Given.Stage, F(e.Given.Roll * Mathf.Rad2Deg), F(e.Given.Traffic), e.Outcome.ToString().ToLowerInvariant(), F(e.Elapsed), e.Stage, e.Stages,
                agent.Arena.Barrier == null ? "" : e.PastWall ? "1" : "0", F(360f * e.Rolled), F(f.PathLength), F(f.MaxHeight), F(f.AirTime),
                F(f.LandingSpeed), F(f.LandingTilt), F(f.ArrivalSpeed), F(end.x), F(end.y), F(end.z), F(f.FinalDistance), F(f.FuelUsed),
                string.Join(",", RewardWeights.Terms.Select(t => F(e.Rewards.Total(t)))), F(e.Rewards.Sum)));
            episodes.Flush();
        }

        /// <summary>Call once per decision, after the cars have been given their new commands.</summary>
        public void TraceAll()
        {
            if (traced == 0) return;
            foreach (RocketCarAgent agent in simulation.Agents) if (!agent.Resting) Trace(agent);
        }

        void Trace(RocketCarAgent agent)
        {
            if (traced == 0 || Number(agent) >= traced) return;
            CarState s = agent.Car.State;
            CarCommand c = agent.Car.Command;
            Vector3 at = s.Position - agent.Arena.Origin;
            traces.WriteLine(string.Join(",", Number(agent), F(agent.Episode.Elapsed), F(at.x), F(at.y), F(at.z),
                F(s.Velocity.magnitude), F(s.Velocity.y), F(s.Up.y), F(Mathf.Atan2(s.Right.y, s.Up.y) * Mathf.Rad2Deg),
                F(Mathf.Asin(Mathf.Clamp(s.Forward.y, -1f, 1f)) * Mathf.Rad2Deg), F(Mathf.Atan2(s.Forward.x, s.Forward.z) * Mathf.Rad2Deg), s.WheelsTouching,
                F(Vector3.Distance(s.Position, agent.Episode.Goal.TargetFrom(s.Position))), F(c.Throttle), F(c.Steer),
                F(c.FrontLeft), F(c.FrontRight), F(c.RearLeft), F(c.RearRight), F(c.Main), F(c.Yaw), F(agent.Episode.Rewards.Sum)));
        }

        static string F(float v) => float.IsNaN(v) ? "" : v.ToString("0.#####", CultureInfo.InvariantCulture);

        public void Dispose()
        {
            episodes.Dispose();
            traces?.Dispose();
        }
    }

    /// <summary>For training: sends what happened in every episode to the trainer, which averages it for TensorBoard and the graphs.</summary>
    public static class TrainingStats
    {
        static readonly string[] rewardNames = RewardWeights.Terms.Select(t => "Reward/" + t).ToArray();

        public static void Report(Simulation simulation, RocketCarAgent agent)
        {
            StatsRecorder stats = Academy.Instance.StatsRecorder;
            Episode e = agent.Episode;
            EpisodeFacts f = e.Facts;
            Lesson lesson = simulation.LessonOf(agent.Slot);
            float success = e.Outcome == Outcome.Success ? 1f : 0f;
            if (simulation.Lessons.Count > 1)       // each level is counted for itself, and all the rest is about the first one, for the sake of which the others are practised
            {
                string level = lesson.Level.Id;
                stats.Add(level + (e.Practice ? "/Practice Success" : "/Success"), success);
                if (!e.Practice) stats.Add(level + "/Reward", e.Rewards.Sum);
                if (!e.Practice) stats.Add(level + "/Difficulty", lesson.Difficulty);
                if (lesson != simulation.Lessons[0]) return;
            }
            foreach ((string name, float past) in PartsTried(lesson.Level.Parts, e.Practice, e.Given.Stage, e.Stage, success > 0f)) stats.Add((e.Practice ? "From Here/" : "Whole Way/") + name, past);
            if (e.Practice)
            {
                stats.Add("Practice/Success", success);
                return;      // everything below is about whole episodes
            }
            stats.Add("Task/Success", success);
            stats.Add("Task/Reward", e.Rewards.Sum);
            stats.Add("Task/Crash", e.Outcome == Outcome.Crash ? 1f : 0f);
            stats.Add("Task/Fall", e.Outcome == Outcome.Fall ? 1f : 0f);
            stats.Add("Task/Timeout", e.Outcome == Outcome.Timeout ? 1f : 0f);
            stats.Add("Task/Flipped", e.Outcome == Outcome.Flipped ? 1f : 0f);
            if (e.Outcome == Outcome.Success)
            {
                stats.Add("Task/Time To Goal", e.Elapsed);
                if (!float.IsNaN(f.LandingSpeed)) stats.Add("Task/Landing Speed", f.LandingSpeed);
                if (!float.IsNaN(f.LandingTilt)) stats.Add("Task/Landing Tilt", f.LandingTilt);
            }
            stats.Add("Task/Max Height", f.MaxHeight);
            stats.Add("Task/Air Time", f.AirTime);
            stats.Add("Task/Fuel Used", f.FuelUsed);
            stats.Add("Task/Stages", (float)e.Stage / e.Stages);
            if (agent.Arena.Barrier != null) stats.Add("Task/Past Wall", e.PastWall ? 1f : 0f);
            if (lesson.Level.NeedsRoll) stats.Add("Task/Full Roll", e.Rolled >= Episode.FullRoll ? 1f : 0f);
            for (int i = 0; i < rewardNames.Length; i++) stats.Add(rewardNames[i], e.Rewards.Total(RewardWeights.Terms[i]));
            stats.Add("Curriculum/Difficulty", lesson.Difficulty);
        }

        /// <summary>
        /// Which obstacles an episode tells something about, and whether it got past them. A whole episode tells about each of them how many cars ever get past it.
        /// One that started further on tells only about the first one it had before it: how good the brain is at just this obstacle.
        /// </summary>
        public static IEnumerable<(string name, float past)> PartsTried(IReadOnlyList<(string name, int goal)> parts, bool practice, int begun, int reached, bool success)
        {
            foreach ((string name, int goal) in parts)
            {
                if (goal < begun) continue;
                yield return (name, success || reached > goal ? 1f : 0f);
                if (practice) yield break;
            }
        }
    }
}
