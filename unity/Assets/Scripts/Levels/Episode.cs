using System.Linq;
using UnityEngine;

namespace RocketCarRL
{
    public enum Outcome { Running, Success, Fall, Crash, Flipped, Timeout }

    /// <summary>Judges one car's attempt: rewards, and how it ended. Knows nothing about ML-Agents.</summary>
    public sealed class Episode
    {
        // What counts as landed. Never relax these to make a result pass.
        public const float GoalRadius = 2f, ParkedSpeed = 1f, ParkedTilt = 25f, ParkedHold = 1f;
        public const int ParkedWheels = 3;
        public const float OnBackLimit = 2f;   // seconds

        const float NearWall = 15f, AboveWall = 1f;     // m before a wall and above its top within which climbing is paid
        public const float NearSurface = 4f;            // m from the surface of a goal to touch within which it counts where the roof points
        const float NearGate = 8f;                      // m before a gate within which it does
        const float NearBay = 8f;                       // m from a parking bay within which it counts whether the car points along it
        const float OnSurface = 0.5f;                   // m from where a car stands on that surface

        // A full roll is one turn about the car's long axis, less the tilt that a landing is allowed, within the flight over the wall. The body
        // may touch nothing meanwhile: tumbling over the ground or over the top of the wall is not a roll.
        public const float FullTurn = 2f * Mathf.PI, FullRoll = 1f - ParkedTilt / 360f;

        public readonly RewardLedger Rewards;
        readonly Arena arena;
        Goal[] goals;
        float initialDistance, previousDistance, parkedFor, heldFor, onBackFor, gateSide, standing, climbed, flightRoll, aligned, contact;
        bool flightCrossed;
        int gates, touches, pointed;    // goals to fly through, to touch, and those for which it counts where the roof or the nose points

        public int Stage { get; private set; }        // goals already reached
        public int Stages => goals.Length;
        public Goal Goal => goals[Mathf.Min(Stage, goals.Length - 1)];    // the current one, in world coordinates
        public Place Place => arena.Level.MeasuredFrom(Mathf.Min(Stage, goals.Length - 1));    // from where the car measures its own on the way there, in arena coordinates
        public float Elapsed { get; private set; }
        public Outcome Outcome { get; private set; }
        public bool Practice { get; private set; }    // started further on, so it says nothing about how good the car is
        public (int Stage, float Roll, float Traffic) Given { get; private set; }      // at the start: goals reached, how far it had turned over (radians), and s that the traffic had been on its way
        public bool PastWall { get; private set; }    // on levels with a wall across the platform
        public float Rolled { get; private set; }     // in the flight over it, landed clean: 0 not at all, 1 a full turn
        public EpisodeFacts Facts { get; private set; }

        /// <summary>
        /// Where the roof should point next: the normal of the goal, which the brain sees. While a roll still has to be done there is no such
        /// direction, until the car has been upside down. A full turn ends just as it began, so without this no brain could see whether its
        /// roll lies ahead or behind, and flying on without one would look as good as having done it.
        /// </summary>
        public Vector3 RoofTowards =>
            !arena.Level.NeedsRoll || Rolled >= FullRoll || Mathf.Abs(flightRoll) >= FullTurn / 2f ? Goal.Normal : Vector3.zero;

        /// <summary>For a person to play with: only an accident ends the drive, however long it lasts and however often the car stops at its goal.</summary>
        public bool Endless;

        /// <summary>Puts the last goal somewhere else on the floor while the car is on its way.</summary>
        public void MoveGoal(Vector3 to) => goals[^1] = goals[^1].Moved(to - goals[^1].Point);

        // Patience: what counts as getting on
        const float Closer = 0.25f, Higher = 0.05f;     // m towards the goal, share of the way up in front of a wall
        readonly float patience;
        float nearest, highest, gotOnAt;

        /// <summary>
        /// With patience, an episode in which nothing has got better for so many seconds is cut off. For the trainer that is the same as running
        /// out of time, so it changes no incentive, but training does not have to watch cars that stand and wait.
        /// </summary>
        public Episode(Arena arena, RewardWeights weights, float patience = 0f)
        {
            this.arena = arena;
            this.patience = patience;
            Rewards = new RewardLedger(weights);
        }

        public void Begin(in EpisodeSetup setup, RocketCar car)
        {
            car.ResetTo(arena.Origin + setup.Position, setup.Rotation, setup.Velocity, setup.Spin);
            goals = new Goal[setup.Goals.Length];
            for (int i = 0; i < goals.Length; i++) goals[i] = setup.Goals[i].Moved(arena.Origin);
            gates = goals.Count(g => g.Kind == GoalKind.Gate);
            touches = goals.Count(g => g.Kind == GoalKind.Touch);
            pointed = goals.Count(g => g.Kind != GoalKind.Park || g.IsBay);
            Elapsed = parkedFor = heldFor = onBackFor = standing = gotOnAt = 0f;
            Outcome = Outcome.Running;
            Rewards.Reset();
            Facts = new EpisodeFacts(car.State, goals[^1]);
            Practice = setup.Practice;
            Stage = setup.Reached;
            Aim(car.State);
            // A metre is worth as much as it would have been on the whole way. Measured from so close, a detour would cost a fortune.
            if (Practice) initialDistance = Mathf.Max(0.5f, setup.WholeWay);
            PastWall = arena.Barrier is { } wall && ToWall(car.State, wall) <= 0f;
            climbed = highest = Climb(car.State);     // what a car is given at the start it has not earned
            flightCrossed = PastWall;       // a practice start behind the wall has flown over it
            Given = (setup.Reached, setup.Rolled, setup.TrafficTime);
            bool landed = IsStanding(car.State);
            (flightRoll, Rolled) = landed ? (0f, Mathf.Min(1f, setup.Rolled / FullTurn)) : (setup.Rolled, 0f);
        }

        static bool IsStanding(in CarState car) => car.WheelsTouching >= ParkedWheels && Vector3.Angle(car.Up, Vector3.up) <= ParkedTilt;

        /// <summary>Adds up how far the car turns over in the air. The flight over the wall is paid for that when the car stands on its wheels again.</summary>
        void FollowRoll(in CarState car, float dt)
        {
            if (car.WheelsTouching == 0)
            {
                flightRoll = car.BodyTouching ? 0f : flightRoll + car.AngularVelocity.z * dt;
                return;
            }
            if (!IsStanding(car)) return;
            if (flightCrossed)
            {
                float turned = Mathf.Min(1f, Mathf.Abs(flightRoll) / FullTurn);
                Rewards.Add(RewardTerm.Roll, Mathf.Max(0f, turned - Rolled));
                Rolled = Mathf.Max(Rolled, turned);
            }
            (flightRoll, flightCrossed) = (0f, false);
        }

        float ToWall(in CarState car, in Barrier wall) => wall.Z - (car.Position.z - arena.Origin.z);

        /// <summary>How far up the car is in front of the wall: 0 on the floor, 1 with its wheels a metre above the top. 0 away from the wall.</summary>
        float Climb(in CarState car) => arena.Barrier is { } wall && ToWall(car, wall) is > 0f and <= NearWall
            ? Mathf.Clamp01((car.Position.y - arena.Origin.y - CarSpec.RestHeight) / (wall.Height + AboveWall)) : 0f;

        /// <summary>What a wall across the platform adds to the rewards. Returns false when the car has gone round it.</summary>
        bool FollowWall(in CarState car, in Barrier wall, float dt)
        {
            bool past = ToWall(car, wall) <= 0f;
            if (!past)
            {
                Rewards.Add(RewardTerm.StartSide, dt / arena.Level.TimeLimit);
                // Only a new height is paid, so hopping up and down earns nothing more.
                float now = Climb(car);
                Rewards.Add(RewardTerm.Height, Mathf.Max(0f, now - climbed));
                climbed = Mathf.Max(climbed, now);
            }
            bool round = past && !PastWall && Mathf.Abs(car.Position.x - arena.Origin.x) > arena.Level.PlatformHalfSize.x;
            if (past && !PastWall) flightCrossed = true;
            PastWall = past;
            FollowRoll(car, dt);
            return !round;
        }

        /// <summary>A goal can ride on a vehicle.</summary>
        void FollowGoal()
        {
            if (Stage < goals.Length) goals[Stage] = arena.Now(goals[Stage]);
        }

        void Aim(in CarState car)
        {
            FollowGoal();
            nearest = previousDistance = Distance(car);
            initialDistance = Mathf.Max(0.5f, previousDistance);
            gateSide = GateSide(car);
            (aligned, contact) = (Aligned(car), Contact(car));
        }

        /// <summary>How far a car is from the surface that a goal lies on: 0 where it would stand on it.</summary>
        float FromSurface(in CarState car) => Vector3.Dot(car.Position - Goal.CarTarget, Goal.Normal);

        /// <summary>
        /// Close to the surface of a goal that has to be touched: how well the roof points where the goal wants it. 1 on the surface, right way
        /// round; 0 the wrong way round, or too far off. A car that hovers upright below a ceiling gets nothing. Likewise in front of a gate, for which
        /// a car may have to lie on its side. Near a parking bay it is the nose that counts: 1 along the bay, either way round, and 0 across it.
        /// </summary>
        float Aligned(in CarState car)
        {
            if (Goal.IsBay) return Mathf.Clamp01(1f - Distance(car) / NearBay) * Mathf.Abs(Vector3.Dot(car.Forward, Goal.Facing * Vector3.forward));
            float near = Goal.Kind switch
            {
                GoalKind.Touch => 1f - FromSurface(car) / NearSurface,
                GoalKind.Gate => 1f + Mathf.Min(0f, GateSide(car)) / NearGate,
                _ => 0f,
            };
            return Mathf.Clamp01(near) * (1f + Vector3.Dot(car.Up, Goal.Normal)) / 2f;
        }

        /// <summary>The share of the wheels that stand on that surface.</summary>
        float Contact(in CarState car) =>
            Goal.Kind == GoalKind.Touch && FromSurface(car) < OnSurface && Vector3.Dot(car.Up, Goal.Normal) > 0.5f ? car.WheelsTouching / 4f : 0f;

        /// <summary>Paid as they grow and charged as they shrink, until the goal is touched. Like the openings to fly through, several such goals share the pay.</summary>
        void FollowSurface(in CarState car)
        {
            (float alignedBefore, float contactBefore) = (aligned, contact);
            (aligned, contact) = (Aligned(car), Contact(car));
            Rewards.Add(RewardTerm.Align, (aligned - alignedBefore) / Mathf.Max(1, pointed));
            Rewards.Add(RewardTerm.Contact, (contact - contactBefore) / Mathf.Max(1, touches));
        }

        float Distance(in CarState car) => Vector3.Distance(car.Position, Goal.TargetFrom(car.Position));

        /// <summary>Distance beyond the plane of a gate; negative in front of it.</summary>
        float GateSide(in CarState car) => Goal.Kind == GoalKind.Gate ? Vector3.Dot(car.Position - Goal.Point, Goal.Facing * Vector3.forward) : 0f;

        public static bool IsParked(in CarState car, in Goal goal) =>
            Vector3.Distance(car.Position, goal.CarTarget) <= GoalRadius
            && car.Velocity.magnitude < ParkedSpeed
            && Vector3.Angle(car.Up, goal.Normal) <= ParkedTilt
            && car.WheelsTouching >= ParkedWheels
            && goal.HasBetweenItsLines(car);

        /// <summary>On the wheels on the surface that the marker is on, and the right way round. Anywhere on it: a car may drive to the marker.</summary>
        bool Holds(in CarState car) =>
            Goal.Kind == GoalKind.Touch && FromSurface(car) < OnSurface && Vector3.Angle(car.Up, Goal.Normal) <= ParkedTilt && car.WheelsTouching >= ParkedWheels;

        /// <summary>On the surface at the marker, moving or not.</summary>
        public static bool IsTouching(in CarState car, in Goal goal) =>
            Vector3.Distance(car.Position, goal.CarTarget) <= GoalRadius
            && Vector3.Angle(car.Up, goal.Normal) <= ParkedTilt
            && car.WheelsTouching >= ParkedWheels;

        /// <summary>Lying on its roof or side: no wheels down, tipped past 60 degrees and barely moving.</summary>
        public static bool IsOnBack(in CarState car) =>
            car.WheelsTouching == 0 && car.Up.y < 0.5f && car.Velocity.magnitude < 1f;

        /// <summary>Call once per physics step, after the wheels have been sensed.</summary>
        public Outcome Tick(in CarState car, float hardestImpact, in CarCommand command, float dt)
        {
            Elapsed += dt;
            FollowGoal();
            Facts.Follow(car, command, dt);
            Rewards.Add(RewardTerm.Time, dt / arena.Level.TimeLimit);

            // Signed: moving away costs exactly what approaching earned, so shuttling back and forth pays nothing.
            // With several goals each is worth its share, so that the total stays the same on every level.
            float distance = Distance(car);
            float gained = (previousDistance - distance) / initialDistance * arena.Level.ShareOf(Mathf.Min(Stage, goals.Length - 1), Stages);
            Rewards.Add(RewardTerm.Progress, gained);
            Rewards.Add(RewardTerm.Approach, Mathf.Max(0f, gained));
            previousDistance = distance;
            FollowSurface(car);
            if (car.BodyTouching) Rewards.Add(RewardTerm.Scrape, dt);

            heldFor = Holds(car) ? heldFor + dt : 0f;

            bool last = Stage == goals.Length - 1;
            // Each wheel that stands on the place to park earns a quarter, and gives it back when it lifts off: hopping pays nothing.
            float before = standing;
            standing = last && Vector3.Distance(car.Position, Goal.CarTarget) <= GoalRadius ? car.WheelsTouching / 4f : 0f;
            Rewards.Add(RewardTerm.Landing, standing - before);

            bool round = arena.Barrier is { } wall && !FollowWall(car, wall, dt);
            parkedFor = last && IsParked(car, Goal) && (Rolled >= FullRoll || !arena.Level.NeedsRoll) ? parkedFor + dt : 0f;
            onBackFor = IsOnBack(car) ? onBackFor + dt : 0f;

            if (round) return End(Outcome.Fall, RewardTerm.Around);
            if (arena.OutOfBounds(car.Position)) return End(Outcome.Fall, RewardTerm.Fall);
            if (hardestImpact >= CarSpec.CrashSpeed) return End(Outcome.Crash, RewardTerm.Crash);
            if (onBackFor >= OnBackLimit) return End(Outcome.Flipped, RewardTerm.Flipped);
            if (parkedFor >= ParkedHold - 1e-4f && !Endless)
            {
                Rewards.Add(RewardTerm.Centre, 1f - Vector3.Distance(car.Position, Goal.CarTarget) / GoalRadius);
                return End(Outcome.Success, RewardTerm.Success);
            }
            if (!last && Reached(car))
            {
                if (Goal.Kind == GoalKind.Gate) Rewards.Add(RewardTerm.Through, 1f / gates);
                if (arena.Level.Checkpoints.Contains(Stage)) Rewards.Add(RewardTerm.Checkpoint, 1f / arena.Level.Checkpoints.Count);
                Stage++;
                Aim(car);
                gotOnAt = Elapsed;
            }
            if (!Endless && (Elapsed >= arena.Level.TimeLimit - 1e-4f || OutOfPatience())) return Outcome = Outcome.Timeout;
            return Outcome.Running;
        }

        bool OutOfPatience()
        {
            if (patience <= 0f) return false;
            if (previousDistance < nearest - Closer) (nearest, gotOnAt) = (previousDistance, Elapsed);
            if (climbed > highest + Higher) (highest, gotOnAt) = (climbed, Elapsed);
            if (parkedFor > 0f) gotOnAt = Elapsed;
            return Elapsed - gotOnAt >= patience;
        }

        bool Reached(in CarState car)
        {
            if (Goal.Kind == GoalKind.Touch) return IsTouching(car, Goal) && heldFor >= Goal.Hold - 1e-4f;
            float side = GateSide(car), before = gateSide;
            gateSide = side;
            if (before >= 0f || side < 0f) return false;
            Vector3 off = Quaternion.Inverse(Goal.Facing) * (car.Position - Goal.Point);
            return Mathf.Abs(off.x) <= Goal.Opening.x / 2f && Mathf.Abs(off.y) <= Goal.Opening.y / 2f;
        }

        Outcome End(Outcome outcome, RewardTerm term)
        {
            Rewards.Add(term);
            if (outcome == Outcome.Success) Stage++;
            return Outcome = outcome;
        }
    }

    /// <summary>What an attempt looked like, for the logs and graphs. Rewards do not depend on any of it.</summary>
    public sealed class EpisodeFacts
    {
        const float MinFlight = 0.1f;    // s without any wheel down before coming down counts as a landing

        public readonly Vector3 Start;
        public readonly float StartHeading;      // degrees
        public readonly Goal FinalGoal;

        public float PathLength { get; private set; }       // m
        public float MaxHeight { get; private set; }        // m the car's wheels rose above the floor
        public float FuelUsed { get; private set; }         // s: total thrust, in seconds of hovering
        public float AirTime { get; private set; }          // s
        public float LandingSpeed { get; private set; } = float.NaN;   // m/s into the surface at the last touchdown
        public float LandingTilt { get; private set; } = float.NaN;    // degrees from the final goal's normal at that moment
        public float ArrivalSpeed { get; private set; } = float.NaN;   // m/s when it last entered the final goal's circle
        public CarState Last { get; private set; }

        float airborneFor;
        bool atGoal;

        public EpisodeFacts(in CarState car, in Goal finalGoal)
        {
            Start = car.Position;
            StartHeading = Mathf.Atan2(car.Forward.x, car.Forward.z) * Mathf.Rad2Deg;
            FinalGoal = finalGoal;
            Last = car;
        }

        public float FinalDistance => Vector3.Distance(Last.Position, FinalGoal.CarTarget);

        public void Follow(in CarState car, in CarCommand command, float dt)
        {
            PathLength += Vector3.Distance(car.Position, Last.Position);
            MaxHeight = Mathf.Max(MaxHeight, car.Position.y - CarSpec.RestHeight);
            float thrust = CarSpec.CornerThrust * (command.FrontLeft + command.FrontRight + command.RearLeft + command.RearRight) + CarSpec.MainThrust * command.Main;
            FuelUsed += thrust / CarSpec.Weight * dt;

            if (car.WheelsTouching == 0)
            {
                airborneFor += dt;
                AirTime += dt;
            }
            else
            {
                if (airborneFor >= MinFlight)
                {
                    LandingSpeed = Mathf.Max(0f, -Vector3.Dot(Last.Velocity, car.Up));
                    LandingTilt = Vector3.Angle(car.Up, FinalGoal.Normal);
                }
                airborneFor = 0f;
            }

            bool inside = Vector3.Distance(car.Position, FinalGoal.CarTarget) <= Episode.GoalRadius;
            if (inside && !atGoal) ArrivalSpeed = car.Velocity.magnitude;
            atGoal = inside;
            Last = car;
        }
    }
}
