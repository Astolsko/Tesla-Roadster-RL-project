using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Turns "tilt like this, push this hard" into the eight policy actions. Scripted pilots and the keyboard's
    /// flight assist use it. It has no powers the brain lacks: same actions, same decision rate.
    /// Signs follow Unity: positive pitch is nose down, positive roll lifts the right side.
    /// </summary>
    public static class FlightControl
    {
        // Angular acceleration in rad/s^2 when one side is at full thrust and the other is off.
        public static readonly float MaxRoll = 2f * CarSpec.CornerThrust * CarSpec.CornerX / CarSpec.Inertia.z;
        public static readonly float MaxPitch = 2f * CarSpec.CornerThrust * CarSpec.CornerZ / CarSpec.Inertia.x;

        /// <summary>
        /// Sets the corner thrusters. Rotation comes first: lift is given up when both do not fit.
        /// Lift is the average thrust, 0 to 1.
        /// </summary>
        public static void Corners(float[] a, float lift, float rollAccel, float pitchAccel)
        {
            float roll = 0.5f * rollAccel / MaxRoll, pitch = 0.5f * pitchAccel / MaxPitch;
            float spread = Mathf.Abs(roll) + Mathf.Abs(pitch);
            if (spread > 0.5f)
            {
                roll *= 0.5f / spread;
                pitch *= 0.5f / spread;
                spread = 0.5f;
            }
            lift = Mathf.Clamp(lift, spread, 1f - spread);
            a[Act.FrontLeft] = Mathf.Clamp01(lift - roll - pitch);
            a[Act.FrontRight] = Mathf.Clamp01(lift + roll - pitch);
            a[Act.RearLeft] = Mathf.Clamp01(lift - roll + pitch);
            a[Act.RearRight] = Mathf.Clamp01(lift + roll + pitch);
        }

        /// <summary>Angular acceleration (pitch, yaw, roll) that turns the car's up vector towards another direction.</summary>
        public static Vector3 TiltTowards(in CarState s, Vector3 wantedUp, float stiffness = 40f, float damping = 10f)
        {
            Vector3 error = s.ToLocal(Vector3.Cross(s.Up, wantedUp));
            return stiffness * error - damping * s.AngularVelocity;
        }

        /// <summary>Points the nose along a level heading with the yaw thruster.</summary>
        public static float YawTowards(in CarState s, Vector3 heading)
        {
            float error = s.ToLocal(Vector3.Cross(s.Forward, heading)).y;
            return Mathf.Clamp((12f * error - 5f * s.AngularVelocity.y) * CarSpec.Inertia.y / CarSpec.YawTorque, -1f, 1f);
        }

        /// <summary>
        /// Flies with the given acceleration (m/s^2, world axes, gravity already handled). Forward push comes from
        /// the main thruster; braking and sideways push come from leaning, since nothing else can provide them.
        /// </summary>
        public static void Fly(float[] a, in CarState s, Vector3 accel, Vector3 heading, float maxTilt = 35f)
        {
            // The main thruster pushes where the nose points now, not where it should point. Without this difference a car can circle a goal for ever.
            Vector3 nose = Vector3.ProjectOnPlane(s.Forward, Vector3.up).normalized;
            float push = Mathf.Clamp(Vector3.Dot(accel, nose), 0f, CarSpec.MainThrust / CarSpec.Mass);
            // Near the floor a leaning car would strike it with its nose or tail, and levelling out takes a moment:
            // go by the height it will have in 0.3 s.
            float height = Mathf.Max(0f, s.Position.y - CarSpec.RestHeight + 0.3f * Mathf.Min(0f, s.Velocity.y));
            maxTilt = Mathf.Min(maxTilt, 2f + 9f * height);
            // The limit is on the direction of the thrust, so a car that is falling with little thrust leans little too.
            float upward = Mathf.Max(1f, accel.y + CarSpec.Gravity);
            Vector3 lean = new Vector3(accel.x, 0f, accel.z) - nose * push;
            lean = Vector3.ClampMagnitude(lean, upward * Mathf.Tan(maxTilt * Mathf.Deg2Rad));
            Vector3 thrust = lean + Vector3.up * upward;

            Vector3 turn = TiltTowards(s, thrust.normalized);
            float lift = Vector3.Dot(thrust, s.Up) / (CarSpec.LiftToWeight * CarSpec.Gravity);
            Corners(a, lift, turn.z, turn.x);
            a[Act.Main] = Mathf.Clamp01(push * CarSpec.Mass / CarSpec.MainThrust);
            a[Act.Yaw] = YawTowards(s, heading);
            a[Act.Throttle] = a[Act.Steer] = 0f;
        }

        /// <summary>
        /// Roll acceleration that turns the car by the remaining angle (radians, positive) and stops it there.
        /// rollIn (0 to 1) is how hard it speeds up. Rolling in gently leaves more thrust for lift.
        /// </summary>
        public static float RollAndStop(float remaining, float rate, float decisionTime, float rollIn = 1f)
        {
            float a = MaxRoll * rollIn;
            float nextRate = rate + a * decisionTime;
            float nextRemaining = remaining - decisionTime * (rate + 0.5f * a * decisionTime);
            if (nextRemaining > 0.2f && nextRate * nextRate / (2f * nextRemaining) < 0.75f * MaxRoll) return a;
            if (remaining > 0.2f && rate > 1.5f) return Mathf.Max(-rate * rate / (2f * remaining), -MaxRoll);
            return Mathf.Clamp(40f * remaining - 10f * rate, -MaxRoll, MaxRoll);
        }

        /// <summary>
        /// Plays a roll forward before committing to it. Returns how high the car will be and how fast it will be
        /// rising when the roll is done, and the highest point any part of the body reaches on the way.
        /// </summary>
        public static (float height, float climb, float top) AfterRoll(
            float height, float climb, float angle, float decisionTime, float rollIn)
        {
            Rolling end = PlayRoll(new Rolling { Height = height, Climb = climb }, angle, decisionTime, rollIn);
            return (end.Height, end.Climb, end.Top);
        }

        /// <summary>A car in the middle of a roll that began at angle 0, seen from behind: m, m/s, radians, rad/s and s.</summary>
        public struct Rolling { public float Height, Climb, Angle, Rate, Top, Seconds; }

        /// <summary>The same until the roll is done, or for as long as it is asked to.</summary>
        public static Rolling PlayRoll(Rolling car, float angle, float decisionTime, float rollIn, float seconds = 5f)
        {
            const int substeps = 3;
            float dt = decisionTime / substeps, accel = 0f;
            for (int i = 0; car.Seconds < seconds && !(angle - car.Angle < RollDoneAngle && Mathf.Abs(car.Rate) < RollDoneRate); i++)
            {
                if (i % substeps == 0) accel = RollAndStop(angle - car.Angle, car.Rate, decisionTime, rollIn);
                float share = 0.5f * Mathf.Abs(accel) / MaxRoll;
                float lift = Mathf.Cos(car.Angle) > UprightEnoughForLift ? 1f - share : share;
                car.Climb += dt * (CarSpec.Gravity * (CarSpec.LiftToWeight * lift * Mathf.Cos(car.Angle) - 1f)
                    - CarSpec.AirDrag * car.Climb * Mathf.Abs(car.Climb) / CarSpec.Mass);
                car.Rate += dt * (accel - CarSpec.AngularDamping * car.Rate);
                car.Angle += dt * car.Rate;
                car.Height += dt * car.Climb;
                car.Top = Mathf.Max(car.Top, car.Height + BodyTop(car.Angle));
                car.Seconds += dt;
            }
            return car;
        }

        /// <summary>How far the body reaches above the car's origin at a given roll angle.</summary>
        public static float BodyTop(float roll)
        {
            float sin = Mathf.Abs(Mathf.Sin(roll)), cos = Mathf.Cos(roll), top = float.MinValue;
            foreach (Bounds part in CarSpec.BodyBoxes)
                top = Mathf.Max(top, part.center.y * cos + part.extents.x * sin + part.extents.y * Mathf.Abs(cos));
            return top;
        }

        // A roll counts as done this close to its target angle (radians) and this slow (rad/s).
        public const float RollDoneAngle = 0.35f, RollDoneRate = 2.5f, UprightEnoughForLift = 0.25f;

        /// <summary>Vertical acceleration for a soft touchdown on the floor: braking is spread over the height left.</summary>
        public static float Settle(in CarState s, float floorHeight = 0f, float fastest = 7f)
        {
            float height = Mathf.Max(0f, s.Position.y - floorHeight - CarSpec.RestHeight);
            float wanted = -Mathf.Clamp(Mathf.Sqrt(2f * 3.5f * height), 0.4f, fastest);
            return Mathf.Clamp(4f * (wanted - s.Velocity.y), -CarSpec.Gravity, 7f);
        }

        /// <summary>
        /// Upside down, the thrusters push away from a ceiling. Returns the thrust, 0 to 1, that slows the climb to a
        /// speed the wheels can catch, over the gap that is left. Gravity does part of the work.
        /// </summary>
        public static float BrakeForCeiling(in CarState s, float gap)
        {
            const float arrivalSpeed = 2f;
            if (s.Up.y > -0.2f || s.Velocity.y < arrivalSpeed) return 0f;
            float slowdown = (s.Velocity.y * s.Velocity.y - arrivalSpeed * arrivalSpeed) / (2f * Mathf.Max(0.2f, gap - 0.25f));
            return Mathf.Clamp01((slowdown - CarSpec.Gravity) / (CarSpec.LiftToWeight * CarSpec.Gravity * -s.Up.y));
        }

        /// <summary>Wheels down: thrusters off, roll straight ahead or back by the given distance and stop.</summary>
        public static void Park(float[] a, in CarState s, float distanceAhead = 0f)
        {
            Act.Idle(a);
            a[Act.Throttle] = Mathf.Clamp(0.5f * distanceAhead - 0.6f * Vector3.Dot(s.Velocity, s.Forward), -1f, 1f);
        }
    }
}
