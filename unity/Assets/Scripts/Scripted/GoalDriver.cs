using System;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Drives to the goal on wheels alone, forwards or in reverse, and stops on it. Proves that the first level can be solved
    /// within its time limit and gives the trained brain something to beat.
    /// </summary>
    public sealed class GoalDriver : IDriver
    {
        const float Braking = 6f;          // m/s^2 it plans with; the tyres can do about twice that
        const float TurnRoom = 7.5f;       // m of floor needed ahead before starting a tight turn
        const float WellAimed = 35f;       // degrees
        const float TurningCircle = 8f;    // m across

        readonly Arena arena;
        readonly Episode episode;
        Way way;

        /// <summary>What it is in the middle of doing: driving backwards, or getting away from a goal that lies within its turning circle.</summary>
        public struct Way { public bool Reversing, Away; }

        public GoalDriver(Arena arena, Episode episode)
        {
            this.arena = arena;
            this.episode = episode;
        }

        public void Decide(in CarState s, float[] a)
        {
            Vector3 toGoal = episode.Goal.CarTarget - s.Position;
            float[] edges = new float[4];
            arena.EdgeDistances(s.Position, s.Forward, edges);
            if (episode.Elapsed < 0.1f) way = new Way { Reversing = IsBehind(s, toGoal) };
            Drive(a, s, toGoal, edges[0], edges[2], ref way);
        }

        /// <summary>To the current goal of a drive, by a car that is seen from the middle of its arena.</summary>
        public static void Drive(float[] a, in CarState s, IDrive drive, ref Way way)
        {
            Span<float> edges = stackalloc float[4];
            drive.Edges(s, edges);
            Drive(a, s, drive.Goal.CarTarget - s.Position, edges[0], edges[2], ref way);
        }

        public static bool IsBehind(in CarState s, Vector3 place) => Vector3.Dot(place, s.Forward) < 0f;

        /// <summary>
        /// Drives to a place on the surface that the car stands on and stops there. Left and right are the car's own, so it works upside
        /// down as well. Ahead and behind are the metres of surface left in both directions.
        /// </summary>
        public static void Drive(float[] a, in CarState s, Vector3 toPlace, float ahead, float behind, ref Way way, float fastest = 18f)
        {
            Act.Idle(a);
            Vector3 toGoal = s.ToLocal(toPlace);
            ref bool reversing = ref way.Reversing;
            float distance = new Vector2(toGoal.x, toGoal.z).magnitude;
            float speed = Vector3.Dot(s.Velocity, s.Forward);
            if (distance < 0.6f * Episode.GoalRadius)
            {
                a[Act.Throttle] = Mathf.Clamp(-0.6f * speed, -1f, 1f);
                return;
            }

            // Reverse to a goal behind. Change direction when a tight turn would run out of floor.
            float bearing = Mathf.Atan2(toGoal.x, toGoal.z) * Mathf.Rad2Deg;
            float offAim = reversing ? 180f - Mathf.Abs(bearing) : Mathf.Abs(bearing);
            float room = reversing ? behind : ahead, roomOtherWay = reversing ? ahead : behind;
            if (offAim > WellAimed && room < TurnRoom && roomOtherWay > room || offAim > 145f) (reversing, offAim) = (!reversing, 180f - offAim);

            // Slow enough to stop at the goal, and slower still while turning towards it.
            float wanted = Mathf.Sqrt(2f * Braking * Mathf.Max(0f, distance - 0.3f));
            wanted = Mathf.Min(wanted, offAim > WellAimed ? 4.5f : fastest);
            if (reversing) wanted = -wanted;
            a[Act.Throttle] = Mathf.Clamp(0.5f * (wanted - speed), -1f, 1f);

            // Front wheels swing the nose, so in reverse the same steering moves the tail the other way.
            float side = toGoal.x / distance;
            // What lies within the turning circle cannot be reached by turning: go straight on until it is well outside.
            way.Away = offAim > WellAimed && distance < TurningCircle * Mathf.Abs(side) * (way.Away ? 1.3f : 1f);
            a[Act.Steer] = way.Away ? 0f : offAim > 90f ? Mathf.Sign(side) : Mathf.Clamp(2.5f * side, -1f, 1f);
        }
    }
}
