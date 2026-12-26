using System;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL
{
    /// <summary>
    /// A scripted proof that the car can physically do something. The pilot half decides actions exactly as the
    /// brain does: eight values, held between decisions. The judge half only measures the car, every physics
    /// step, and never looks at what the pilot thinks it is doing.
    /// </summary>
    public abstract class Manoeuvre : IDriver
    {
        public abstract string Id { get; }
        public abstract string Title { get; }
        public abstract string PassMark { get; }
        public virtual float TimeLimit => 15f;

        public string Phase { get; protected set; } = "";
        public bool Passed { get; private set; }
        public string Failure { get; private set; }
        public float Elapsed { get; private set; }
        public bool Finished => Passed || Failure != null;
        public EpisodeSetup Setup { get; private set; }
        public virtual Goal? VisibleGoal => null;

        /// <summary>Total roll since the start in radians, counting full turns.</summary>
        public float Roll { get; private set; }

        protected Vector3 Heading { get; private set; }
        protected float DecisionTime { get; private set; }

        public static readonly string[] Ids = { "hover", "wall", "roll", "ceiling" };

        public static Manoeuvre Create(string id) => id switch
        {
            "hover" => new Hover(),
            "wall" => new ClearWall(),
            "roll" => new FullRoll(),
            "ceiling" => new CeilingStick(),
            _ => throw new ArgumentException($"Unknown manoeuvre '{id}'. Known: {string.Join(", ", Ids)}"),
        };

        public void Begin(uint seed, RocketCar car, float decisionTime)
        {
            Random random = Random.CreateFromIndex(seed);
            DecisionTime = decisionTime;
            Setup = Start(ref random);
            car.ResetTo(Setup.Position, Setup.Rotation);
            Heading = Setup.Rotation * Vector3.forward;
        }

        protected abstract EpisodeSetup Start(ref Random random);
        public abstract void Decide(in CarState s, float[] actions);
        protected abstract void Measure(in CarState s, RocketCar car, float dt);

        public void Judge(RocketCar car, float dt)
        {
            if (Finished) return;
            CarState s = car.State;
            Elapsed += dt;
            Roll += s.AngularVelocity.z * dt;
            Measure(s, car, dt);
            if (!Finished && s.Position.y < -2f) Fail("fell off the platform");
            if (!Finished && Elapsed >= TimeLimit) Fail($"not done after {TimeLimit:0} s (phase: {Phase})");
        }

        protected void Pass() => Passed = true;
        protected void Fail(string why) => Failure ??= why;

        /// <summary>Upright on the floor and stopped, by the project's definition of landed except for the place.</summary>
        protected static bool IsSettled(in CarState s) =>
            s.WheelsTouching >= Episode.ParkedWheels && s.Velocity.magnitude < Episode.ParkedSpeed
            && Vector3.Angle(s.Up, Vector3.up) <= Episode.ParkedTilt && s.Position.y < 2f;

        protected static EpisodeSetup At(ref Random random, float x, float z, float jitter, float headingJitter) =>
            EpisodeSetup.OnFloor(new Vector2(x + random.NextFloat(-jitter, jitter), z + random.NextFloat(-jitter, jitter)),
                random.NextFloat(-headingJitter, headingJitter), new Vector2(x, z));
    }

    /// <summary>Take off and hold still in the air.</summary>
    public sealed class Hover : Manoeuvre
    {
        const float Height = 3f, Hold = 5f;
        float inBand;

        public override string Id => "hover";
        public override string Title => "Hover";
        public override string PassMark => "stay within 0.25 m of 3 m height and 0.75 m of the start, under 8 degrees of tilt, for 5 s";

        protected override EpisodeSetup Start(ref Random random) => At(ref random, 0f, 4f, 3f, 180f);

        public override void Decide(in CarState s, float[] a)
        {
            Phase = inBand > 0f ? "holding" : "climbing";
            Vector3 error = new Vector3(Setup.Position.x, Height, Setup.Position.z) - s.Position;
            Vector3 accel = 2.5f * error - 3f * s.Velocity;
            accel.y = Mathf.Clamp(5f * error.y - 4f * s.Velocity.y, -6f, 6f);
            FlightControl.Fly(a, s, accel, Heading, 15f);
        }

        protected override void Measure(in CarState s, RocketCar car, float dt)
        {
            Vector3 off = s.Position - Setup.Position;
            bool good = Mathf.Abs(s.Position.y - Height) < 0.25f && new Vector2(off.x, off.z).magnitude < 0.75f
                && Vector3.Angle(s.Up, Vector3.up) < 8f;
            inBand = good ? inBand + dt : 0f;
            if (inBand >= Hold) Pass();
        }
    }

    /// <summary>Drive at a 4 m wall, jump over it and park on a goal behind it.</summary>
    public sealed class ClearWall : Manoeuvre
    {
        float parkedFor;
        bool crossed;

        public override string Id => "wall";
        public override string Title => "Jump a 4 m wall";
        public override Goal? VisibleGoal => Setup.Goal;
        public override string PassMark => "cross above the wall without touching it, then stay landed on the goal behind it for 1 s";

        protected override EpisodeSetup Start(ref Random random) => EpisodeSetup.OnFloor(
            new Vector2(random.NextFloat(-6f, 6f), random.NextFloat(-37f, -33f)), random.NextFloat(-12f, 12f),
            new Vector2(random.NextFloat(-6f, 6f), random.NextFloat(0f, 7f)));

        public override void Decide(in CarState s, float[] a) =>
            Phase = WallPilot.Decide(a, s, Setup.Goal.CarTarget, new Barrier(ProvingGround.WallZ, ProvingGround.WallHeight));

        protected override void Measure(in CarState s, RocketCar car, float dt)
        {
            if (car.BodyTouched) Fail("the body touched something");
            if (Mathf.Abs(s.Position.z - ProvingGround.WallZ) < 0.5f)
                crossed = s.Position.y - CarSpec.RestHeight > ProvingGround.WallHeight;   // wheels above it too
            parkedFor = Episode.IsParked(s, Setup.Goal) ? parkedFor + dt : 0f;
            if (crossed && parkedFor >= Episode.ParkedHold) Pass();
        }
    }

    /// <summary>Jump, turn one full roll in the air and land clean.</summary>
    public sealed class FullRoll : Manoeuvre
    {
        const float LaunchSpeed = 8f;
        enum Step { Climb, Roll, Land }
        Step step;
        float settledFor, airborneRoll;

        public override string Id => "roll";
        public override string Title => "One full roll";
        public override string PassMark => "roll through at least 350 degrees in the air, then settle upright for 1 s without the body touching";

        protected override EpisodeSetup Start(ref Random random) => At(ref random, 0f, 2f, 3f, 180f);

        public override void Decide(in CarState s, float[] a)
        {
            Act.Idle(a);
            float remaining = 2f * Mathf.PI - Roll;
            if (step == Step.Climb && s.Velocity.y > LaunchSpeed) step = Step.Roll;
            if (step == Step.Roll && remaining < FlightControl.RollDoneAngle && Mathf.Abs(s.AngularVelocity.z) < FlightControl.RollDoneRate) step = Step.Land;
            Phase = step.ToString().ToLowerInvariant();

            switch (step)
            {
                case Step.Climb:
                    FlightControl.Fly(a, s, new Vector3(0f, 8f, 0f), Heading);
                    break;
                case Step.Roll:
                    RollAbout(a, s, Heading, FlightControl.RollAndStop(remaining, s.AngularVelocity.z, DecisionTime));
                    break;
                default:
                    if (s.WheelsTouching >= 3) { FlightControl.Park(a, s); break; }
                    Vector3 accel = -1.5f * new Vector3(s.Velocity.x, 0f, s.Velocity.z);
                    accel.y = FlightControl.Settle(s);
                    FlightControl.Fly(a, s, accel, Heading, 20f);
                    break;
            }
        }

        /// <summary>
        /// Rolls while keeping the nose level on its heading. Lift is full while the car is upright; past that it is
        /// only what the caller asks for.
        /// </summary>
        public static void RollAbout(float[] a, in CarState s, Vector3 heading, float rollAccel, float liftWhenOver = 0f)
        {
            Vector3 nose = 40f * s.ToLocal(Vector3.Cross(s.Forward, heading)) - 10f * s.AngularVelocity;
            FlightControl.Corners(a, s.Up.y > FlightControl.UprightEnoughForLift ? 1f : liftWhenOver, rollAccel, nose.x);
            a[Act.Yaw] = Mathf.Clamp(nose.y * CarSpec.Inertia.y / CarSpec.YawTorque, -1f, 1f);
        }

        protected override void Measure(in CarState s, RocketCar car, float dt)
        {
            if (s.WheelsTouching == 0) airborneRoll += s.AngularVelocity.z * dt;
            if (car.BodyTouched) Fail("the body touched something");
            settledFor = IsSettled(s) && Elapsed > 1f ? settledFor + dt : 0f;
            if (settledFor < Episode.ParkedHold) return;
            if (airborneRoll * Mathf.Rad2Deg >= 350f) Pass();
            else Fail($"only rolled {airborneRoll * Mathf.Rad2Deg:0} degrees");
        }
    }

    /// <summary>Jump, half-roll, catch the ceiling on the wheels, drive along it, let go, half-roll and land.</summary>
    public sealed class CeilingStick : Manoeuvre
    {
        const float Hold = 3f, DriveDistance = 5f;
        const float ContactHeight = ProvingGround.CeilingHeight - CarSpec.RestHeight;
        enum Step { Climb, RollOver, Reach, Stick, LetGo, RollBack, Land }
        Step step;
        float stuckFor, longestStick, settledFor, stickPhaseTime, driven, rollIn = 1f;
        Vector3 caughtAt;
        bool caught;

        public override string Id => "ceiling";
        public override string Title => "Stick to a 12 m ceiling";
        public override string PassMark => "hang from the ceiling on at least 3 wheels for 3 s, drive 5 m along it, then land upright without the body touching";
        public override float TimeLimit => 20f;

        protected override EpisodeSetup Start(ref Random random) => At(ref random, 0f, ProvingGround.CeilingZ - 3f, 2.5f, 20f);

        public override void Decide(in CarState s, float[] a)
        {
            Act.Idle(a);
            float rate = s.AngularVelocity.z;
            float gap = ContactHeight - s.Position.y;
            switch (step)
            {
                case Step.Climb:
                    // Upside down nothing can push the car up any more, so it must launch with enough momentum to
                    // reach the ceiling after the half-roll. A little too much is fine: past the halfway point
                    // thrust points down and can brake. Far too much and it arrives before it has turned.
                    foreach (float strength in new[] { 0.75f, 0.85f, 0.65f, 0.95f, 0.55f })
                    {
                        (float height, float climb, float top) =
                            FlightControl.AfterRoll(s.Position.y, s.Velocity.y, Mathf.PI, DecisionTime, strength);
                        float peak = height + Mathf.Max(0f, climb) * climb / (2f * CarSpec.Gravity);
                        if (climb <= 0f || peak < ContactHeight + 0.6f || top > ProvingGround.CeilingHeight + 0.4f) continue;
                        rollIn = strength;
                        step = Step.RollOver;
                        break;
                    }
                    break;
                case Step.RollOver:
                    if (Mathf.PI - Roll < FlightControl.RollDoneAngle && Mathf.Abs(rate) < FlightControl.RollDoneRate) step = Step.Reach;
                    if (s.WheelsTouching >= 3) step = Step.Stick;
                    break;
                case Step.Reach:
                    if (s.WheelsTouching >= 3) step = Step.Stick;
                    break;
                case Step.Stick:
                    if (stickPhaseTime > 4.2f) step = Step.LetGo;
                    break;
                case Step.LetGo:
                    if (s.WheelsTouching == 0) step = Step.RollBack;
                    break;
                case Step.RollBack:
                    if (2f * Mathf.PI - Roll < FlightControl.RollDoneAngle && Mathf.Abs(rate) < FlightControl.RollDoneRate) step = Step.Land;
                    break;
            }
            Phase = step switch
            {
                Step.RollOver => "half-roll", Step.Reach => "coasting up", Step.Stick => "on the ceiling",
                Step.LetGo => "letting go", Step.RollBack => "half-roll back", _ => step.ToString().ToLowerInvariant(),
            };

            switch (step)
            {
                case Step.Climb:
                    FlightControl.Fly(a, s, new Vector3(0f, 8f, 0f), Heading);
                    break;
                case Step.RollOver:
                    FullRoll.RollAbout(a, s, Heading, FlightControl.RollAndStop(Mathf.PI - Roll, rate, DecisionTime, rollIn), FlightControl.BrakeForCeiling(s, gap));
                    break;
                case Step.Reach:
                    Vector3 level = FlightControl.TiltTowards(s, Vector3.down);
                    FlightControl.Corners(a, FlightControl.BrakeForCeiling(s, gap), level.z, level.x);
                    a[Act.Yaw] = FlightControl.YawTowards(s, Heading);
                    break;
                case Step.Stick:
                    stickPhaseTime += DecisionTime;
                    float speed = Vector3.Dot(s.Velocity, s.Forward);
                    a[Act.Throttle] = stickPhaseTime > 0.6f && stickPhaseTime < 2.8f ? Mathf.Clamp(3.5f - speed, -1f, 1f) : Mathf.Clamp(-0.6f * speed, -1f, 1f);
                    break;
                case Step.LetGo:
                    FlightControl.Corners(a, 0.8f, 0f, 0f);
                    break;
                case Step.RollBack:
                    FullRoll.RollAbout(a, s, Heading, FlightControl.RollAndStop(2f * Mathf.PI - Roll, rate, DecisionTime));
                    break;
                default:
                    if (s.WheelsTouching >= 3) { FlightControl.Park(a, s); break; }
                    Vector3 accel = -1.5f * new Vector3(s.Velocity.x, 0f, s.Velocity.z);
                    accel.y = FlightControl.Settle(s);
                    FlightControl.Fly(a, s, accel, Heading, 20f);
                    break;
            }
        }

        protected override void Measure(in CarState s, RocketCar car, float dt)
        {
            if (car.BodyTouched) Fail("the body touched something");
            bool hanging = s.WheelsTouching >= 3 && s.Up.y < -0.9f && s.Position.y > ProvingGround.CeilingHeight - 1.5f;
            if (hanging && !caught) { caught = true; caughtAt = s.Position; }
            stuckFor = hanging ? stuckFor + dt : 0f;
            longestStick = Mathf.Max(longestStick, stuckFor);
            if (hanging) driven = Mathf.Max(driven, Vector3.Distance(s.Position, caughtAt));

            settledFor = IsSettled(s) && caught ? settledFor + dt : 0f;
            if (settledFor < Episode.ParkedHold) return;
            if (longestStick < Hold) Fail($"only stuck for {longestStick:0.0} s");
            else if (driven < DriveDistance) Fail($"only drove {driven:0.0} m along the ceiling");
            else Pass();
        }
    }
}
