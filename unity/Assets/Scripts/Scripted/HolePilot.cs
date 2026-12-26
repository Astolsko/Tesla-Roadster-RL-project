using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Flies up in front of the wall, lines up with the hole, goes straight through it and parks behind the wall. Proves that the level can be
    /// solved. In the hole it leans as little as possible: a leaning car is taller and wider.
    /// </summary>
    public sealed class HolePilot : IDriver
    {
        const float LineUp = 7f, Clear = 3.2f;             // m before the wall where it lines up, and behind it where its tail is out of the hole
        const float Approach = 7f, Through = 6.5f;         // m/s
        const float Off = 0.3f, Drift = 0.5f;              // m from the axis of the hole and m/s across it with which it goes in

        readonly IDrive drive;
        bool goes;

        public HolePilot(IDrive drive) => this.drive = drive;

        /// <summary>Whether it is through and no part of the car is in the hole any more.</summary>
        public static bool IsThrough(in CarState seen) => seen.Position.z > Clear;

        public void Decide(in CarState world, float[] a)
        {
            CarState s = drive.See(world);
            Vector3 p = s.Position, hole = new(LevelHole.Middle.x, LevelHole.Middle.y - CarSpec.Middle, 0f);
            if (drive.Stage > 0 && IsThrough(s))
            {
                WallPilot.Land(a, s, drive.Goal.CarTarget, LevelHole.Middle.y);
                return;
            }

            Vector2 off = new(hole.x - p.x, hole.y - p.y), drift = new(s.Velocity.x, s.Velocity.y);
            bool straight = Vector3.Angle(Vector3.ProjectOnPlane(s.Forward, Vector3.up), Vector3.forward) < 8f;
            if (drive.Elapsed < 0.05f) goes = p.z > -Clear;                 // a practice start in the hole has lined up already
            else if (p.z < -Clear) goes = Mathf.Abs(off.x) < (goes ? 2f : 1f) * Off && Mathf.Abs(off.y) < (goes ? 2f : 1f) * Off && drift.magnitude < (goes ? 2f : 1f) * Drift && straight;

            float speed = goes ? Through : Mathf.Clamp(1.2f * (-LineUp - p.z), -3f, Approach);
            Vector3 accel = new(3f * off.x - 3.2f * s.Velocity.x, Mathf.Clamp(6f * off.y - 5f * s.Velocity.y, -6f, 7f), Mathf.Clamp(2f * (speed - s.Velocity.z), -5f, 5f));
            FlightControl.Fly(a, s, accel, Vector3.forward, goes ? 8f : 25f);
        }
    }
}
