using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Flies over the parked cars to a point above the free bay, lines up with it there and comes straight down. Proves that the car park can be solved. A brain can do
    /// better than to stop in the air first.
    /// </summary>
    public sealed class BayPilot : IDriver
    {
        const float Above = 2.4f;                       // m above the place where it will stand
        const float Roofs = 1.6f;                       // m of height that clear the parked cars
        const float Off = 0.25f, Drift = 0.4f, Turned = 5f;     // m, m/s and degrees with which it starts to come down
        const float Fast = 9f, RowInFront = 8f;         // m/s; m between the bay and the front of the row before it

        readonly IDrive drive;
        bool down;

        public BayPilot(IDrive drive) => this.drive = drive;

        public void Decide(in CarState world, float[] a)
        {
            CarState s = drive.See(world);
            Goal bay = drive.Goal;
            Vector3 to = bay.CarTarget - s.Position, level = new(s.Velocity.x, 0f, s.Velocity.z), along = bay.Facing * Vector3.forward;
            float height = -to.y;
            to.y = 0f;
            if (Vector3.Dot(along, s.Forward) < 0f) along = -along;    // either way round
            if (s.WheelsTouching >= 3 && bay.HasBetweenItsLines(s))
            {
                FlightControl.Park(a, s, Vector3.Dot(to, s.Forward));
                return;
            }

            if (drive.Elapsed < 0.05f) down = height < Roofs && to.magnitude < 2f;       // a practice start between the parked cars is on its way down already
            float still = down ? 3f : 1f;
            down = to.magnitude < still * Off && level.magnitude < still * Drift && Vector3.Angle(Vector3.ProjectOnPlane(s.Forward, Vector3.up), along) < still * Turned
                || down && height < Roofs && s.WheelsTouching < 3;                         // standing over a line: up again
            float speed = Mathf.Min(Fast, Mathf.Sqrt(2f * 3f * to.magnitude));
            if (height < Roofs && !down) speed = Mathf.Min(speed, Mathf.Max(0f, 1.2f * (to.magnitude - RowInFront - 4f)));
            Vector3 accel = to.magnitude < 3f ? 2f * to - 3f * level : 2f * (to.normalized * speed - level);
            accel.y = down ? FlightControl.Settle(s, 0f, 3f) : Mathf.Clamp(5f * (Above - height) - 4f * s.Velocity.y, -6f, 7f);
            FlightControl.Fly(a, s, accel, to.magnitude > 5f ? to.normalized : along, down ? 12f : 25f);
        }
    }
}
