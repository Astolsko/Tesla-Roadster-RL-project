using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Takes off, rolls over, catches the ceiling on its wheels, drives to the marker on it, lets go, rolls back and parks on the floor.
    /// Proves that the level can be solved. Upside down nothing can push the car up, so it has to carry enough momentum from take-off. It climbs
    /// straight ahead and turns to the marker only on the ceiling: a car that is still turning when it rolls dips its nose. If it does not
    /// arrive, it rolls on, lands, drives back under the marker and tries again.
    /// </summary>
    public sealed class CeilingPilot : IDriver
    {
        const float Boost = 8f, CatchAfter = 2.2f, Before = 2f;     // m/s^2 up; s from take-off to the ceiling; m before the marker to arrive there
        const float Fastest = 6f, OnCeiling = 4.5f;                 // m/s along the ground while climbing, and on the ceiling
        const float Enough = 0.35f;                                 // m past the ceiling that the car would rise: it arrives with 2.6 m/s, so it need not brake
        const float Highest = 6f, Under = 4f;                       // m above the floor on the way to the goal; m from the place below the marker to climb from

        enum Step { Climb, RollOver, Reach, Drive, LetGo, RollBack, Brake, Land }

        readonly IDrive drive;
        readonly Rect ceiling;
        readonly float decisionTime;
        Step step;
        GoalDriver.Way onFloor, onCeiling;
        float turned, rollIn;
        Vector3 nose;      // where it points while it rolls

        /// <summary>The ceiling as seen from below, along x and z.</summary>
        public CeilingPilot(IDrive drive, Rect? ceiling = null, float decisionTime = 0.06f)
        {
            this.drive = drive;
            this.ceiling = ceiling ?? new Rect(-LevelCeiling.HalfSize, 2f * LevelCeiling.HalfSize);
            this.decisionTime = decisionTime;
        }

        /// <summary>Whether it is upright again after the marker and has caught its fall.</summary>
        public bool IsDown => step == Step.Land && drive.Stage > 0;

        /// <summary>From a practice start it goes on where that start is on the way.</summary>
        void Begin(in CarState s)
        {
            turned = drive.Rolled;
            nose = Level(s.Forward);
            rollIn = 0.75f;
            bool down = drive.Stage > 0;
            step = turned >= Episode.FullTurn - 0.01f ? Step.Land
                : s.WheelsTouching >= 3 && s.Up.y < 0f ? (down ? Step.LetGo : Step.Drive)
                : turned <= 0f ? (down ? Step.Land : Step.Climb) : down ? Step.RollBack : Step.RollOver;
            (onFloor, onCeiling) = (default, new GoalDriver.Way { Reversing = GoalDriver.IsBehind(s, drive.Goal.CarTarget - s.Position) });
        }

        static Vector3 Level(Vector3 v) => Vector3.ProjectOnPlane(v, Vector3.up).normalized;

        public void Decide(in CarState world, float[] a)
        {
            CarState s = drive.See(world);
            if (drive.Elapsed < 0.05f) Begin(s);
            Vector3 target = drive.Goal.CarTarget, way = target - s.Position;
            way.y = 0f;
            float rate = s.AngularVelocity.z;

            // How far it has turned: the spin says roughly, the angle to the horizon exactly.
            turned += rate * decisionTime;
            float angle = Mathf.Atan2(s.Right.y, s.Up.y);
            turned = step == Step.Climb ? 0f : angle + Episode.FullTurn * Mathf.Round((turned - angle) / Episode.FullTurn);

            if (step == Step.Climb)
            {
                // As soon as any roll would carry the car to the ceiling, take the one that keeps its body lowest on the way.
                float lowest = float.MaxValue;
                for (float strength = 0.55f; strength < 0.97f; strength += 0.05f)
                {
                    (float height, float climb, float top) = FlightControl.AfterRoll(s.Position.y, s.Velocity.y, Mathf.PI, decisionTime, strength);
                    if (climb <= 0f || height + climb * climb / (2f * CarSpec.Gravity) < LevelCeiling.Height - CarSpec.RestHeight + Enough || top >= lowest) continue;
                    (step, rollIn, lowest) = (Step.RollOver, strength, top);
                }
            }
            if (step == Step.RollOver && Mathf.PI - turned < FlightControl.RollDoneAngle && Mathf.Abs(rate) < FlightControl.RollDoneRate) step = Step.Reach;
            if (step is Step.RollOver or Step.Reach && s.WheelsTouching >= 3) (step, onCeiling) = (Step.Drive, new GoalDriver.Way { Reversing = GoalDriver.IsBehind(s, way) });
            if (step is Step.RollOver or Step.Reach or Step.Drive && s.WheelsTouching == 0 && s.Velocity.y < -1f) step = Step.RollBack;     // missed it, or fell off
            if (step == Step.Drive && drive.Stage > 0) step = Step.LetGo;
            if (step == Step.LetGo && s.WheelsTouching == 0) (step, nose) = (Step.RollBack, Level(s.Forward));
            if (step == Step.RollBack && Episode.FullTurn - turned < FlightControl.RollDoneAngle && Mathf.Abs(rate) < FlightControl.RollDoneRate) step = Step.Brake;
            if (step == Step.Brake && s.Velocity.y > -2f) step = Step.Land;
            bool again = step == Step.Land && drive.Stage == 0 && s.WheelsTouching >= 3;
            if (again && way.magnitude < Under && s.Velocity.magnitude < 1f) (step, turned, nose) = (Step.Climb, 0f, Level(s.Forward));

            Act.Idle(a);
            switch (step)
            {
                case Step.Climb:
                    float speed = Mathf.Clamp((Vector3.Dot(way, nose) - Before) / CatchAfter, 0f, Fastest);
                    Vector3 accel = 2f * Mathf.Max(0f, speed - Vector3.Dot(s.Velocity, nose)) * nose;      // braking would tilt it
                    accel.y = Boost;
                    FlightControl.Fly(a, s, accel, nose, 10f);
                    break;
                case Step.RollOver:
                    FullRoll.RollAbout(a, s, nose, FlightControl.RollAndStop(Mathf.PI - turned, rate, decisionTime, rollIn));      // as it was played forward: no braking
                    break;
                case Step.Reach:
                    Vector3 level = FlightControl.TiltTowards(s, Vector3.down);
                    FlightControl.Corners(a, 0f, level.z, level.x);
                    a[Act.Yaw] = FlightControl.YawTowards(s, nose);
                    break;
                case Step.Drive:
                    GoalDriver.Drive(a, s, way, Room(s, 1f), Room(s, -1f), ref onCeiling, OnCeiling);
                    break;
                case Step.LetGo:
                    FlightControl.Corners(a, 0.65f, 0f, 0f);       // just enough: the wheels hold on with the car's weight, 0.56 of full thrust
                    break;
                case Step.RollBack:
                    FullRoll.RollAbout(a, s, nose, FlightControl.RollAndStop(Episode.FullTurn - turned, rate, decisionTime));
                    break;
                case Step.Brake:
                    // It falls at 8 m/s and more. Only a level car has all its lift, so going anywhere has to wait.
                    FlightControl.Fly(a, s, Vector3.up * CarSpec.Gravity, nose, 0f);
                    break;
                case Step.Land when s.WheelsTouching >= 3:
                    GoalDriver.Drive(a, s, drive, ref onFloor);          // to the ring, or below the marker for another attempt
                    break;
                default:
                    WallPilot.Land(a, s, drive.Stage > 0 ? target : s.Position, Highest);
                    break;
            }
        }

        /// <summary>Metres of ceiling left in front of the car, or behind it.</summary>
        float Room(in CarState s, float direction)
        {
            Vector3 d = direction * s.Forward;
            float x = Mathf.Abs(d.x) < 1e-3f ? 1e3f : ((d.x > 0f ? ceiling.xMax : ceiling.xMin) - s.Position.x) / d.x, z = Mathf.Abs(d.z) < 1e-3f ? 1e3f : ((d.z > 0f ? ceiling.yMax : ceiling.yMin) - s.Position.z) / d.z;
            return Mathf.Max(0f, Mathf.Min(x, z));
        }
    }
}
