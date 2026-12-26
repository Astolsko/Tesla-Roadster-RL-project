using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Jumps the wall with one full roll and parks behind it. Proves that the level can be solved. Nothing can push the car up while it is
    /// upside down, so it shoots up steeply first and rolls while it flies on over the wall like a thrown stone.
    /// </summary>
    public sealed class RollPilot : IDriver
    {
        const float Speed = 7f, Low = 1.2f;                         // m/s and m above the floor on the way to the wall
        const float Launch = 7.5f, Boost = 8f, BeforeWall = 0.5f;   // m/s up when the roll begins, m/s^2, and s before the car is above the wall

        enum Step { Approach, ShootUp, Roll, Land }

        readonly Arena arena;
        readonly Episode episode;
        readonly float decisionTime;
        Step step;
        float turned;

        public RollPilot(Arena arena, Episode episode, float decisionTime = 0.06f)
        {
            this.arena = arena;
            this.episode = episode;
            this.decisionTime = decisionTime;
        }

        /// <summary>From a practice start it goes on where that start is on the way.</summary>
        (Step, float) Begin(in CarState s)
        {
            float given = episode.Given.Roll;
            Step first = given >= Episode.FullTurn - 0.01f ? Step.Land : given > 0f ? Step.Roll : s.WheelsTouching > 0 ? Step.Approach : Step.ShootUp;
            return (first, given);
        }

        public void Decide(in CarState world, float[] a)
        {
            CarState s = world.SeenFrom(arena.Origin);
            if (episode.Elapsed < 0.05f) (step, turned) = Begin(s);
            Barrier wall = arena.Barrier.Value;
            Vector3 goal = episode.Goal.CarTarget - arena.Origin, toGoal = goal - s.Position;
            toGoal.y = 0f;
            Vector3 heading = toGoal.normalized, level = new(s.Velocity.x, 0f, s.Velocity.z);
            float toWall = wall.Z - s.Position.z;

            // How far it has turned: the spin says roughly, the angle to the horizon exactly.
            turned += s.AngularVelocity.z * decisionTime;
            float angle = Mathf.Atan2(s.Right.y, s.Up.y);
            if (step == Step.Roll) turned = angle + Episode.FullTurn * Mathf.Round((turned - angle) / Episode.FullTurn);
            float remaining = Episode.FullTurn - turned;

            if (step == Step.Approach && toWall <= Mathf.Max(0f, s.Velocity.z) * (Mathf.Max(0f, Launch - s.Velocity.y) / Boost + BeforeWall)) step = Step.ShootUp;
            if (step == Step.ShootUp && s.Velocity.y > Launch && s.Position.y - CarSpec.RestHeight > wall.Height - 0.5f) (step, turned) = (Step.Roll, angle);
            if (step == Step.Roll && remaining < FlightControl.RollDoneAngle && Mathf.Abs(s.AngularVelocity.z) < FlightControl.RollDoneRate) step = Step.Land;

            Vector3 accel = 2f * (heading * Speed - level);
            switch (step)
            {
                case Step.Approach when toWall > 15f && s.WheelsTouching >= 2:
                    Act.Idle(a);
                    a[Act.Throttle] = 1f;
                    a[Act.Steer] = Mathf.Clamp(3f * s.ToLocal(heading).x, -1f, 1f);
                    break;
                case Step.Approach:
                    accel.y = Mathf.Clamp(5f * (Low + CarSpec.RestHeight - s.Position.y) - 4f * s.Velocity.y, -6f, 7f);
                    FlightControl.Fly(a, s, accel, heading, 25f);
                    break;
                case Step.ShootUp:
                    accel.y = Boost;
                    FlightControl.Fly(a, s, accel, heading, 15f);
                    break;
                case Step.Roll:
                    Act.Idle(a);
                    FullRoll.RollAbout(a, s, Vector3.ProjectOnPlane(s.Forward, Vector3.up).normalized, FlightControl.RollAndStop(remaining, s.AngularVelocity.z, decisionTime));
                    break;
                default:
                    WallPilot.Decide(a, s, goal, wall);
                    break;
            }
        }
    }
}
