using System;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Connects one car to ML-Agents. Simulation decides when it observes, acts and is judged; ML-Agents' own
    /// automatic stepping is off, so everything happens in one fixed order.
    /// </summary>
    [RequireComponent(typeof(RocketCar))]
    public sealed class RocketCarAgent : Agent
    {
        public const string BehaviorName = "RocketCar";

        /// <summary>Used when neither a trainer nor a trained brain drives.</summary>
        public IDriver Driver;

        public RocketCar Car { get; private set; }
        public Arena Arena { get; private set; }
        public Episode Episode { get; private set; }
        public int Slot { get; private set; }

        /// <summary>Has finished and stands still until the next wave. It is neither judged nor asked for decisions.</summary>
        public bool Resting { get; private set; }
        public bool Asked { get; private set; }         // has the brain been asked for a decision in this episode?
        public int Unasked { get; private set; }        // episodes that were over before that
        public uint Episodes { get; private set; }      // begun so far

        /// <summary>Raised when an episode is over, before the car is moved to its next start.</summary>
        public event Action<RocketCarAgent> Finished;

        readonly float[] observations = new float[Observations.Size];
        readonly float[] actions = new float[Act.Count];
        Simulation simulation;

        /// <summary>
        /// A complete car without its looks; the prefab and the tests are both made from it. It is inactive, and so
        /// are its copies, because activating one can start an episode at once: call Attach first.
        /// </summary>
        public static RocketCarAgent Build()
        {
            GameObject car = RocketCar.BuildBody();
            car.SetActive(false);
            var brain = car.AddComponent<BehaviorParameters>();
            brain.BehaviorName = BehaviorName;
            brain.BrainParameters.VectorObservationSize = Observations.Size;
            brain.BrainParameters.NumStackedVectorObservations = 1;
            brain.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(Act.Count);
            return car.AddComponent<RocketCarAgent>();
        }

        public void Attach(Simulation owner, int slot)
        {
            simulation = owner;
            Slot = slot;
            Car = GetComponent<RocketCar>();
            Arena = owner.ArenaOf(slot);
            Episode = new Episode(Arena, owner.LessonOf(slot).Weights, owner.Args.Patience);
        }

        public override void OnEpisodeBegin()
        {
            if (!simulation.Ready) return;    // still waking up and cannot be moved yet: Simulation will call again
            if (Resting)
            {
                Car.Freeze();
                return;
            }
            Asked = false;
            Episode.Begin(simulation.NextEpisode(Slot, Episodes++), Car);
            simulation.Rays.CastOne(Slot);
        }

        public void Restart()
        {
            Resting = false;
            OnEpisodeBegin();
        }

        /// <summary>Judges the state the last physics step produced. A finished episode restarts immediately, unless it is time to rest.</summary>
        public void Tick(float dt)
        {
            if (Resting) return;
            Outcome outcome = Episode.Tick(Car.State, Car.HardestImpact, Car.Command, dt);
            AddReward(Episode.Rewards.TakePending());
            if (outcome == Outcome.Running) return;
            if (!Asked)
            {
                // Over within the 0.06 s before its first decision, as when a practice start is about to hit something. ML-Agents reports no second end
                // without a decision in between, and it says nothing about the brain: nobody hears of it.
                Unasked++;
                SetReward(0f);
                OnEpisodeBegin();
                return;
            }

            Finished?.Invoke(this);
            Resting = simulation.AfterEpisode(this);
            simulation.Rays.CastOne(Slot);    // the last observation must show where the car is now
            // Running out of time is not a consequence of the last action, so the value estimate carries on past it.
            if (outcome == Outcome.Timeout) EpisodeInterrupted();
            else EndEpisode();
        }

        public void Observe(Span<float> into) => Observations.Write(into, Car, Arena, Episode.Place, Episode.Goal, Episode.RoofTowards, simulation.Rays, Slot);

        public override void CollectObservations(VectorSensor sensor)
        {
            Asked = true;
            Observe(observations);
            sensor.AddObservation(observations);
        }

        public override void OnActionReceived(ActionBuffers buffers)
        {
            ActionSegment<float> a = buffers.ContinuousActions;
            Car.Command = CarCommand.FromActions(new ReadOnlySpan<float>(a.Array, a.Offset, a.Length));
        }

        public override void Heuristic(in ActionBuffers buffers)
        {
            if (simulation.Brain != null) simulation.Brain.Output(Slot).CopyTo(actions);
            else
            {
                Act.Idle(actions);
                Driver?.Decide(Car.State, actions);
            }
            ActionSegment<float> output = buffers.ContinuousActions;
            for (int i = 0; i < Act.Count; i++) output[i] = actions[i];
        }
    }
}
