using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Unity.MLAgents;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL
{
    /// <summary>
    /// A level full of cars, advanced in a fixed order every physics step: feel the wheels, judge the result,
    /// decide (every few steps), apply forces, and let the physics engine move everything.
    /// All cars on a level share one arena, except where something moves: there every car has a road of its own. Several levels can be practised at once.
    /// </summary>
    public sealed class Simulation : MonoBehaviour
    {
        public RocketCarAgent CarPrefab;
        public MaterialSet Materials;
        public GoalMarker GoalMarker;     // shows the lead car's goal

        public EnvArgs Args { get; private set; }
        public IReadOnlyList<Lesson> Lessons => lessons;     // one for each level
        public Arena Arena => lessons.Count == 0 ? null : lessons[0].Arenas[0];     // the lead car's
        public SensorRays Rays { get; private set; }
        public Manoeuvre Watching { get; private set; }
        public bool Ready { get; private set; }
        public IReadOnlyList<RocketCarAgent> Agents => agents;
        public float Difficulty => lessons[0].Difficulty;

        /// <summary>The first car: the one a person drives and the camera follows.</summary>
        public RocketCarAgent Lead => agents[0];

        /// <summary>If set, drives every car. Otherwise each car asks its own driver, or the trainer.</summary>
        public Brain Brain;

        /// <summary>Decides whether a car that has just finished an episode stops instead of starting the next one.</summary>
        public Func<RocketCarAgent, bool> Rests;

        /// <summary>All cars start together, in one arena, and head for the same goals, as in a race.</summary>
        public bool Together { get; private set; }

        readonly List<RocketCarAgent> agents = new();
        readonly List<Lesson> lessons = new();
        (Lesson lesson, Arena arena)[] places = Array.Empty<(Lesson, Arena)>();     // of each car
        CarFleet fleet;
        EpisodeLog log;
        int step;

        public void Load(EnvArgs args, bool visible, bool together = false)
        {
            Unload();
            Args = args;
            Together = together;
            Time.fixedDeltaTime = 1f / args.PhysicsHz;
            Academy.Instance.AutomaticSteppingEnabled = false;
            // ML-Agents restarts every agent on its first ever step. Let that pass while there are none, so that
            // loading a level works the same way the first time as every other time.
            if (Academy.Instance.TotalStepCount == 0) Academy.Instance.EnvironmentStep();
            Layers.ApplyCollisionMatrix();

            Assign(args.Level.Split(','), visible ? Materials : null);
            Rays = new SensorRays();
            fleet = new CarFleet();
            for (int i = 0; i < args.Cars; i++)
            {
                RocketCarAgent agent = Instantiate(CarPrefab);
                agent.name = $"Car {i}";
                agent.Attach(this, i);
                if (!visible)
                    foreach (CarVisuals visuals in agent.GetComponentsInChildren<CarVisuals>(true)) DestroyImmediate(visuals.gameObject);
                fleet.Add(agent.Car);
                Rays.Add(agent.Car);
                agents.Add(agent);
            }
            foreach (RocketCarAgent agent in agents)
            {
                agent.gameObject.SetActive(true);
                if (visible) agent.Car.Body.interpolation = RigidbodyInterpolation.Interpolate;
            }
            if (args.EpisodeLog != null) log = new EpisodeLog(this, args.EpisodeLog, args.TraceLog, args.Episodes, args.Traces);
            Ready = true;
            foreach (RocketCarAgent agent in agents) agent.OnEpisodeBegin();
        }

        /// <summary>Deals the levels out to the cars in turn. A level named twice gets twice as many.</summary>
        void Assign(string[] levels, MaterialSet materials)
        {
            if (levels.Length > Args.Cars) throw new ArgumentException($"{levels.Length} levels need at least as many cars, not {Args.Cars}");
            float edge = 0f;
            places = new (Lesson, Arena)[Args.Cars];
            foreach (string id in levels.Distinct())
            {
                Level level = Level.Create(id);
                int[] cars = Enumerable.Range(0, Args.Cars).Where(i => levels[i % levels.Length] == id).ToArray();
                float from = lessons.Count == 0 ? 0f : edge + Lesson.Room(level).x / 2f;
                var lesson = new Lesson(level, Args, level.HasTraffic && !Together ? cars.Length : 1, materials, from, out edge);
                lessons.Add(lesson);
                for (int i = 0; i < cars.Length; i++) places[cars[i]] = (lesson, lesson.Arenas[lesson.Arenas.Length == 1 ? 0 : i]);
            }
        }

        public Arena ArenaOf(int slot) => places[slot].arena;
        public Lesson LessonOf(int slot) => places[slot].lesson;

        // ---- episodes

        /// <summary>Same seed, car and episode number, same start: any run or evaluation can be repeated exactly.</summary>
        public EpisodeSetup SampleEpisode(int slot, uint episode)
        {
            if (!Together) return Sample(slot, episode);
            EpisodeSetup leader = Sample(0, episode);
            for (uint attempt = 0; ; attempt++)
            {
                EpisodeSetup mine = Sample(slot, episode + 1000003u * attempt);
                if (Vector3.Distance(mine.Position, leader.Goals[0].CarTarget) < 8f && attempt < 100) continue;
                (mine.Goals, mine.TrafficTime) = (leader.Goals, leader.TrafficTime);
                return mine;
            }
        }

        EpisodeSetup Sample(int slot, uint episode)
        {
            uint seed = Args.Seed ?? 1u;
            uint start = unchecked(seed * 73856093u ^ (uint)slot * 19349663u ^ episode * 83492791u);
            // The top bit keeps the starts used for evaluation and those used for training apart for good.
            start = seed >= EnvArgs.FirstEvaluationSeed ? start | 0x80000000u : start & 0x7FFFFFFFu;
            Random random = Random.CreateFromIndex(start == uint.MaxValue ? 0x80000000u : start);
            Lesson lesson = LessonOf(slot);
            EpisodeSetup setup = lesson.Level.Sample(ref random, lesson.Difficulty);
            // Decided last, so that all other starts are the same with and without practice.
            return Args.Practice > 0f && random.NextFloat() < Args.Practice ? lesson.Level.Practise(ref random, setup, lesson.Difficulty) : setup;
        }

        /// <summary>The next start of a car. On a road of its own the obstacles are put in place for it; in a shared arena they stand where they are.</summary>
        public EpisodeSetup NextEpisode(int slot, uint episode)
        {
            EpisodeSetup setup = SampleEpisode(slot, episode);
            Arena arena = ArenaOf(slot);
            if (!arena.Level.HasTraffic) return setup;
            if (!Together) arena.SetDifficulty(LessonOf(slot).Difficulty);
            arena.RestartTraffic(setup.TrafficTime);
            return setup;
        }

        /// <summary>Called by each car when it has finished an episode. Returns whether it should stop now.</summary>
        public bool AfterEpisode(RocketCarAgent agent)
        {
            if (!agent.Episode.Practice) LessonOf(agent.Slot).Report(agent.Episode.Outcome == Outcome.Success);
            return Rests != null && Rests(agent);
        }

        /// <summary>Puts every car back at a start line at the same moment.</summary>
        public void StartWave()
        {
            foreach (RocketCarAgent agent in agents) agent.Restart();
        }

        // ---- demonstrations

        /// <summary>Hands the lead car to a scripted pilot until StopWatching is called.</summary>
        public void Watch(string manoeuvre, uint seed)
        {
            Watching = Manoeuvre.Create(manoeuvre);
            Watching.Begin(seed, Lead.Car, Args.DecisionPeriod / (float)Args.PhysicsHz);
            Lead.Driver = Watching;
        }

        public void StopWatching(IDriver next)
        {
            Watching = null;
            Lead.Driver = next;
            Lead.EndEpisode();
        }

        // ---- stepping

        void FixedUpdate()
        {
            if (Arena != null) StepOnce(Time.fixedDeltaTime);
        }

        /// <summary>Everything up to the physics engine's own step, which must follow.</summary>
        public void StepOnce(float dt)
        {
            foreach (Lesson lesson in lessons)
                foreach (Arena arena in lesson.Arenas) arena.AdvanceTraffic(dt);
            fleet.SenseWheels();
            if (Watching != null) Watching.Judge(Lead.Car, dt);
            else foreach (RocketCarAgent agent in agents) agent.Tick(dt);

            if (step++ % Args.DecisionPeriod == 0)
            {
                Rays.CastAll();
                if (Brain != null) Think();
                foreach (RocketCarAgent agent in agents)
                    if (!agent.Resting) agent.RequestDecision();
                Academy.Instance.EnvironmentStep();
                log?.TraceAll();
            }
            fleet.ApplyForces(dt);
        }

        void Think()
        {
            Brain.Resize(agents.Count);
            for (int i = 0; i < agents.Count; i++) agents[i].Observe(Brain.Input(i));
            Brain.Think();
        }

        void LateUpdate()
        {
            if (Arena != null && GoalMarker != null) GoalMarker.Show(Watching != null ? Watching.VisibleGoal : Lead.Episode.Goal);
        }

        public void Unload()
        {
            Ready = false;
            Watching = null;
            log?.Dispose();
            log = null;
            foreach (RocketCarAgent agent in agents) DestroyImmediate(agent.gameObject);
            agents.Clear();
            fleet?.Dispose();
            Rays?.Dispose();
            foreach (Lesson lesson in lessons)
                foreach (Arena arena in lesson.Arenas) arena.Destroy();
            lessons.Clear();
            Rests = null;
            Brain = null;
            step = 0;
        }

        void OnDestroy()
        {
            log?.Dispose();
            fleet?.Dispose();
            Rays?.Dispose();
        }
    }
}
