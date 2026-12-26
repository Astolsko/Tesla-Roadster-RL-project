using System.Collections.Generic;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Slips through a slot that is narrower than the car is wide, and parks behind it. Proves that the level can be solved. It lines up far in
    /// front of the wall, runs at the slot on a slanting line, shoots up, lies down on its side just before the wall and gets up behind it.
    /// On its side it can push itself to the right, where its roof is, but not to the left. So it comes in a little too far to the left.
    /// </summary>
    public sealed class SlotPilot : IDriver
    {
        const float Speed = 9f, RunUp = 13f;                // m/s along z; m to get up to speed
        const float Boost = 7.6f, Climb = 5.6f;             // m/s^2 up at the end of the run, until it is this fast (m/s) and lies down
        const float Clear = 2.75f;                          // m from the middle of the wall at which no part of the car is in the slot
        const float Sinks = 2.4f;                           // m that it loses between lying down and the slot, compared with a flight in a straight line
        const float TooFar = 0.2f, TooFast = 0.4f;          // m and m/s to the left

        static readonly float RollSeconds, RollBegins, LineX, Sideways;
        static SlotPilot()
        {
            const float onSide = 2f * Clear / Speed;
            List<KnifeEdge.Moment> path = KnifeEdge.Play(Climb, onSide);
            (int from, int to) = KnifeEdge.Lying(path, onSide);
            KnifeEdge.Moment lying = path[from], inside = path[(from + to) / 2];
            Sideways = -inside.SpeedX - TooFast;            // brought along, so that little is left of it in the slot
            RollSeconds = lying.Seconds;
            RollBegins = -Clear - Speed * RollSeconds;
            LineX = Target - TooFar - lying.X - Sideways * RollSeconds;     // where it has to be when the roll begins
        }

        /// <summary>Where the car's origin belongs in the slot: the middle of its body is a little closer to its roof.</summary>
        static float Target => LevelSlot.Middle.x - CarSpec.Middle;

        /// <summary>The slanting line of the run.</summary>
        static float Line(float z) => LineX + (z - RollBegins) * Sideways / Speed;

        enum Step { LineUp, Run, LieDown, GetUp, Land }

        /// <summary>What depends on the room there is.</summary>
        public sealed class Room
        {
            public float LineUpAt = -30f;       // z of the last place in front of the wall to line up
            public float Low = 2.3f;            // m above the floor on the run. A short run has to begin higher up
            public float Through = 7.1f;        // m above the floor in the slot. The higher, the more room to catch the fall behind it
            public float RunsOnFrom = -99f;     // z from which on whoever is already fast and in line runs on without lining up
        }

        readonly IDrive drive;
        readonly Room room;
        readonly float decisionTime;
        GoalDriver.Way onFloor;
        Step step;
        bool shoots;

        public SlotPilot(IDrive drive, Room room = null, float decisionTime = 0.06f) => (this.drive, this.room, this.decisionTime) = (drive, room ?? new Room(), decisionTime);

        /// <summary>Whether it is through and upright again.</summary>
        public bool IsThrough => step == Step.Land;

        /// <summary>From a practice start it goes on where that start is on the way, unless it would have to swerve on the run: then it lines up again.</summary>
        Step Begin(Vector3 p, Vector3 v, float angle)
        {
            if (p.z > Clear) return Mathf.Abs(angle) > 0.3f ? Step.GetUp : Step.Land;
            if (Mathf.Abs(angle) > 0.3f || p.z > RollBegins) return Step.LieDown;
            float seconds = (RollBegins - p.z) / Speed;
            return p.z > room.RunsOnFrom && v.z > 0.5f * Speed && Mathf.Abs(p.x + v.x * seconds - LineX) < 1.5f * seconds * seconds + 0.2f ? Step.Run : Step.LineUp;
        }

        public void Decide(in CarState world, float[] a)
        {
            CarState s = drive.See(world);
            Vector3 p = s.Position, v = s.Velocity;
            float angle = Mathf.Atan2(-s.Right.y, s.Up.y), rate = -s.AngularVelocity.z;      // positive with the roof to the right
            float runFrom = Mathf.Max(room.LineUpAt, RollBegins - Speed * Climb / Boost - RunUp), toRoll = -Clear - v.z * RollSeconds - p.z;

            if (drive.Elapsed < 0.05f) (step, shoots, onFloor) = (Begin(p, v, angle), false, default);
            if (step == Step.LineUp && Mathf.Abs(p.x - Line(runFrom)) < 0.35f && Mathf.Abs(p.z - runFrom) < 0.6f && Mathf.Abs(p.y - room.Low) < 0.4f && v.magnitude < 0.7f
                && Vector3.Angle(s.Forward, Vector3.forward) < 8f) step = Step.Run;
            if (step == Step.Run && toRoll <= 0.5f * decisionTime * v.z) step = Step.LieDown;
            if (step == Step.LieDown && p.z > Clear) step = Step.GetUp;
            if (step == Step.GetUp && Mathf.Abs(angle) < 0.35f && Mathf.Abs(rate) < 2.5f) step = Step.Land;

            Act.Idle(a);
            float drag = CarSpec.AirDrag * v.z * v.z / CarSpec.Mass, ahead = 3f * (Speed - v.z) + drag;
            switch (step)
            {
                case Step.LineUp:
                    Vector3 off = new(Line(runFrom) - p.x, room.Low - p.y, runFrom - p.z);
                    Vector3 wanted = Vector3.ClampMagnitude(1.2f * new Vector3(off.x, 0f, off.z), 6f);
                    Vector3 accel = 2f * (wanted - new Vector3(v.x, 0f, v.z));
                    accel.y = Mathf.Clamp(6f * off.y - 5f * v.y, -6f, 7f);
                    // Tilted as much as it takes to stop before the wall. The more it tilts, the less lift is left.
                    float stop = v.z > 0f ? v.z * v.z / (2f * Mathf.Max(0.5f, -4.5f - p.z)) : 0f;
                    FlightControl.Fly(a, s, accel, Vector3.forward, Mathf.Clamp(1.2f * Mathf.Atan(stop / CarSpec.Gravity) * Mathf.Rad2Deg, 20f, 35f));
                    break;
                case Step.Run:
                    float slant = Sideways / Speed, sideways = 5f * (Line(p.z) - p.x) + 5f * (slant * v.z - v.x) + slant * (ahead - drag);
                    // It shoots up as late as possible, just so hard that it will be at the right height in the slot.
                    // On a short run it is still getting faster, so it goes by the speed that it will have.
                    float soon = Mathf.Max(v.z, Speed), left = -Clear - soon * RollSeconds - p.z, t = Mathf.Max(0.06f, left / soon), coast = -(p.z + left) / soon;
                    float up = (room.Through + Sinks - p.y - v.y * (t + coast)) / (0.5f * t * t + coast * t);
                    shoots |= up > 0.95f * Boost || v.y > 1.5f;
                    if (!shoots) up = 6f * (room.Low - p.y) - 5f * v.y;
                    FlightControl.Fly(a, s, new Vector3(sideways, Mathf.Clamp(up, -6f, Boost), Mathf.Clamp(ahead, -5f, CarSpec.MainThrust / CarSpec.Mass)), Vector3.forward, 25f);
                    break;
                case Step.LieDown:
                case Step.GetUp:
                    float turn = KnifeEdge.Turn(angle, rate, step == Step.LieDown ? KnifeEdge.OnSide : 0f, decisionTime);
                    Vector3 nose = 40f * s.ToLocal(Vector3.Cross(s.Forward, Vector3.forward)) - 10f * s.AngularVelocity;
                    float push = 14f * (Target - p.x) - 7f * v.x;     // m/s^2 to the right
                    float lift = step == Step.LieDown && angle > 1.1f ? Mathf.Clamp01(push / (CarSpec.LiftToWeight * CarSpec.Gravity)) : KnifeEdge.Lift(angle, turn);
                    FlightControl.Corners(a, lift, -turn, nose.x);
                    a[Act.Yaw] = Mathf.Clamp(nose.y * CarSpec.Inertia.y / CarSpec.YawTorque, -1f, 1f);
                    a[Act.Main] = Mathf.Clamp01(ahead * CarSpec.Mass / CarSpec.MainThrust);
                    break;
                case Step.Land when s.WheelsTouching >= 3:
                    GoalDriver.Drive(a, s, drive, ref onFloor);          // it may have come down short of the ring
                    break;
                default:
                    WallPilot.Land(a, s, drive.Goal.CarTarget, LevelSlot.Middle.y);
                    break;
            }
        }
    }
}
