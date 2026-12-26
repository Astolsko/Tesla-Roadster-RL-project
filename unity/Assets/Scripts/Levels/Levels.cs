using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL
{
    /// <summary>A flat platform with nothing on it. Drive to the goal and stop there.</summary>
    public sealed class LevelDrive : Level
    {
        public const string LevelId = "Drive";
        const float MinGoalDistance = 8f;

        public override string Id => LevelId;
        public override string Title => "Drive";
        public override string Task => "Stop inside the ring for one second";
        public override float TimeLimit => 20f;
        public override bool HasPractice => true;
        public override Vector2 PlatformHalfSize => new(25f, 25f);
        public override Block[] Blocks(float difficulty) => new[] { Floor(PlatformHalfSize) };

        // Harder means a goal further away and closer to an edge, so there is less room to overshoot.
        public override EpisodeSetup Sample(ref Random random, float difficulty)
        {
            float maxDistance = Mathf.Lerp(14f, 60f, difficulty);
            float goalMargin = Mathf.Lerp(7f, 2.5f, difficulty);
            const float startMargin = 4f;
            while (true)
            {
                Vector2 start = PointInside(ref random, startMargin), goal = PointInside(ref random, goalMargin);
                float distance = Vector2.Distance(start, goal);
                if (distance >= MinGoalDistance && distance <= maxDistance)
                    return EpisodeSetup.OnFloor(start, random.NextFloat(0f, 360f), goal);
            }
        }

        Vector2 PointInside(ref Random random, float margin) => new(
            random.NextFloat(-PlatformHalfSize.x + margin, PlatformHalfSize.x - margin),
            random.NextFloat(-PlatformHalfSize.y + margin, PlatformHalfSize.y - margin));
    }

    /// <summary>Rows of pillars: steer round things instead of straight at the goal.</summary>
    public sealed class LevelZigzag : Level
    {
        public const string LevelId = "Zigzag";
        public override string Id => LevelId;
        public override string Title => "Zigzag";
        public override string Task => "Weave through the pillars, then stop inside the ring";
        public override float TimeLimit => 30f;
        public override Vector2 PlatformHalfSize => new(16f, 36f);
        public override bool HasPractice => true;

        public const float FirstRow = -16f, Apart = 10f;    // m, along z
        public const int Rows = 4;
        public static float Gap(float difficulty) => Mathf.Lerp(6f, 3.4f, difficulty);

        public override Block[] Blocks(float difficulty) =>
            Pillars(0f, PlatformHalfSize.x - 0.6f, FirstRow, Apart, Rows, Gap(difficulty)).Prepend(Floor(PlatformHalfSize)).ToArray();

        public override EpisodeSetup Sample(ref Random random, float difficulty)
        {
            Vector2 start = Within(ref random, -11f, 11f, -32f, -25f);
            float heading = random.NextFloat(-1f, 1f) * Mathf.Lerp(15f, 60f, difficulty);
            return EpisodeSetup.OnFloor(start, heading, PastThePillars(0f, PlatformHalfSize.x, FirstRow, Apart, Rows)
                .Append(EpisodeSetup.FloorGoal(random.NextFloat(-12f, 12f), random.NextFloat(23f, 32f))).ToArray());
        }

        /// <summary>
        /// From somewhere on the way through the pillars, driving: in a gap or between two rows, which leaves one row less to pass each time. A quarter
        /// starts close to the goal.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            if (random.NextFloat() < 0.25f) return base.Practise(ref random, whole, difficulty);
            float z = random.NextFloat(FirstRow - 6f, FirstRow + Rows * Apart), gap = Gap(difficulty), room = PlatformHalfSize.x - 2.3f;
            int row = Mathf.Clamp(Mathf.CeilToInt((z - FirstRow - BehindPillars) / Apart), 0, Rows);      // the one it has to pass next
            float From(int r, ref Random dice) => NearestGap(dice.NextFloat(-0.7f, 0.7f) * room, r, gap);
            float next = From(Mathf.Min(row, Rows - 1), ref random), last = NearestGap(next + random.NextFloat(-1f, 1f), Mathf.Max(0, row - 1), gap);
            float share = Mathf.Clamp01((z - FirstRow - (row - 1) * Apart) / Apart), bend = Mathf.SmoothStep(0f, 1f, share);
            float slope = row is 0 or Rows ? 0f : (next - last) * 6f * share * (1f - share) / Apart;
            float x = row == 0 ? next : row == Rows ? last : Mathf.Lerp(last, next, bend);
            float heading = Mathf.Atan(slope) * Mathf.Rad2Deg + random.NextFloat(-10f, 10f), speed = random.NextFloat(2f, 9f);
            return new EpisodeSetup
            {
                Position = new Vector3(Mathf.Clamp(x + random.NextFloat(-0.3f, 0.3f), -room, room), CarSpec.RestHeight, z), Rotation = Quaternion.Euler(0f, heading, 0f),
                Velocity = speed * (Quaternion.Euler(0f, heading, 0f) * Vector3.forward), Goals = whole.Goals, Practice = true, Reached = row, WholeWay = whole.WholeWayTo(row),
            };
        }
    }

    /// <summary>A wall right across the platform. Jump it and land behind it.</summary>
    public class LevelWall : Level
    {
        public const string LevelId = "Wall";
        public override string Id => LevelId;
        public override string Title => "Wall jump";
        public override string Task => "Jump the wall and stop inside the ring behind it";
        public override float TimeLimit => 20f;
        public override bool HasPractice => true;
        public override Vector2 PlatformHalfSize => new(20f, 34f);

        public static float WallHeight(float difficulty) => Mathf.Lerp(1f, 4f, difficulty);

        public override Block[] Blocks(float difficulty) => new[]
        {
            Floor(PlatformHalfSize),
            new Block(Surface.Wall, new Vector3(0f, WallHeight(difficulty) / 2f, 0f), new Vector3(2f * PlatformHalfSize.x, WallHeight(difficulty), 1f)),
        };

        public override Barrier? WallAcross(float difficulty) => new Barrier(0f, WallHeight(difficulty));

        public override EpisodeSetup Sample(ref Random random, float difficulty) => EpisodeSetup.OnFloor(
            Within(ref random, -14f, 14f, -30f, -15f), random.NextFloat(-1f, 1f) * Mathf.Lerp(10f, 50f, difficulty), Within(ref random, -15f, 15f, 9f, 30f));

        /// <summary>
        /// From somewhere along a good flight from the start to the goal: still rolling up to the wall, climbing, above it or coming down.
        /// A car that only explores never leaves the ground on this level, so it would never find out what flying is for. A quarter starts
        /// close to the goal instead: whoever comes out of the air is too fast to park by luck.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            if (random.NextFloat() < 0.25f) return base.Practise(ref random, whole, difficulty);
            const float runUp = 14f, room = 3f;               // m before the wall where the climb begins, and from the wall within which it must be over
            const float braking = 2.5f, steepest = 4f;        // m/s^2 before the goal, m/s up or down
            Vector3 from = whole.Position, to = whole.Goal.CarTarget, way = to - from;
            float z = random.NextFloat(-runUp, to.z), over = WallHeight(difficulty) + random.NextFloat(1.2f, 3f);
            float Height(float at) => over * Mathf.SmoothStep(0f, 1f, at < 0f ? Mathf.InverseLerp(-runUp, -room, at) : Mathf.InverseLerp(to.z, room, at));

            float metres = way.magnitude / way.z;             // of way for every metre along z
            float left = (to.z - z) * metres, height = Height(z);
            Vector3 direction = way.normalized + (Height(z + 0.1f) - Height(z - 0.1f)) / 0.2f / metres * Vector3.up;
            Vector3 velocity = Mathf.Min(random.NextFloat(3f, 9f), Mathf.Sqrt(2f * braking * left)) * direction;
            velocity *= Mathf.Min(1f, steepest / Mathf.Max(1e-3f, Mathf.Abs(velocity.y)));

            // Nothing goes to plan in the air. On the floor and at the goal there is less room for surprises.
            float loose = Mathf.Min(1f, height, left / 6f);
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most * loose;
            float side = PlatformHalfSize.x - 2.3f;           // a car is 2.3 m from its centre to a corner
            return new EpisodeSetup
            {
                Position = new Vector3(Mathf.Clamp(from.x + way.x * (z - from.z) / way.z + Off(ref random, 2f), -side, side), CarSpec.RestHeight + height, z),
                Rotation = Quaternion.Euler(0f, Mathf.Atan2(way.x, way.z) * Mathf.Rad2Deg + random.NextFloat(-30f, 30f), 0f)
                    * Quaternion.Euler(Off(ref random, 15f), 0f, Off(ref random, 15f)),
                Velocity = velocity + new Vector3(Off(ref random, 1.5f), Off(ref random, 1.5f), Off(ref random, 1.5f)),
                Goals = whole.Goals, Practice = true, WholeWay = Vector3.Distance(from, to),
            };
        }
    }

    /// <summary>The same jump, with one full roll on the way.</summary>
    public sealed class LevelRoll : LevelWall
    {
        public new const string LevelId = "Roll";
        public override string Id => LevelId;
        public override string Title => "Barrel roll";
        public override string Task => "Jump the wall with one full roll in the air, then stop inside the ring";
        public override bool NeedsRoll => true;

        /// <summary>
        /// As for the wall alone, with the roll in it: half of the cars start somewhere in the roll above the wall, a sixth on the climb before it, and the rest
        /// behind the wall with the roll done. The car shoots up, rolls while it flies on like a thrown stone, and comes down.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            const float strongestClimb = 7.5f, whileRolling = 0.8f * CarSpec.Gravity;    // m/s^2 up, and down while the rockets point all ways
            float kind = random.NextFloat();
            if (kind < 1f / 3f)
            {
                EpisodeSetup after = base.Practise(ref random, whole, difficulty);
                while (after.Position.z < 3f) after = base.Practise(ref random, whole, difficulty);
                after.Rolled = 2f * Mathf.PI;
                return after;
            }

            Vector3 from = whole.Position, to = whole.Goal.CarTarget, way = to - from;
            float seconds = random.NextFloat(1.35f, 1.6f), launch = random.NextFloat(6f, 8f), speed = random.NextFloat(4f, 8f);     // of the roll, m/s up, m/s along z
            float height = Mathf.Max(WallHeight(difficulty) + random.NextFloat(0.3f, 1.5f), launch * launch / (2f * strongestClimb));    // where the roll begins
            float middle = random.NextFloat(-1f, 1f), z, up, climb, share = 0f;
            if (kind < 0.5f)
            {
                float push = launch * launch / (2f * height), t = random.NextFloat() * launch / push;    // s since it left the ground
                (up, climb) = (push * t * t / 2f, push * t);
                z = middle - speed * (seconds / 2f + launch / push - t);
            }
            else
            {
                float t = random.NextFloat() * seconds;
                (up, climb, share) = (height + launch * t - whileRolling * t * t / 2f, launch - whileRolling * t, t / seconds);
                z = middle + speed * (t - seconds / 2f);
            }
            float loose = Mathf.Min(1f, up), side = PlatformHalfSize.x - 2.3f;
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most * loose;
            float turned = 2f * Mathf.PI * share * share * (3f - 2f * share);     // speeds up, then slows down
            z = Mathf.Max(z, from.z);
            return new EpisodeSetup
            {
                Position = new Vector3(Mathf.Clamp(from.x + way.x * (z - from.z) / way.z + Off(ref random, 2f), -side, side), CarSpec.RestHeight + up, z),
                Rotation = Quaternion.Euler(0f, Mathf.Atan2(way.x, way.z) * Mathf.Rad2Deg + random.NextFloat(-20f, 20f), 0f)
                    * Quaternion.Euler(Off(ref random, 8f), 0f, turned * Mathf.Rad2Deg + Off(ref random, 8f)),
                Velocity = new Vector3(speed * way.x / way.z + Off(ref random, 1f), climb + Off(ref random, 0.5f), speed + Off(ref random, 1f)),
                Spin = new Vector3(0f, 0f, 2f * Mathf.PI * 6f * share * (1f - share) / seconds),
                Goals = whole.Goals, Practice = true, Rolled = turned, WholeWay = Vector3.Distance(from, to),
            };
        }
    }

    /// <summary>A ramp and a loop. The full course has both, and no other level teaches them.</summary>
    public sealed class LevelLoop : Level
    {
        public const string LevelId = "Loop";
        public const float LoopX = -3f, LoopZ = 6f;
        public override string Id => LevelId;
        public override string Title => "Loop";
        public override string Task => "Take the ramp, drive all the way round the loop, then stop inside the ring";
        public override float TimeLimit => 30f;
        public override Vector2 PlatformHalfSize => new(16f, 40f);
        public override bool HasPractice => true;

        const float RampZ = -22f, RampLength = 7f;      // m
        static float RampDegrees(float difficulty) => Mathf.Lerp(5f, 12f, difficulty);

        public override Block[] Blocks(float difficulty) => new[] { Floor(PlatformHalfSize), RampUp(LoopX, RampZ, 6f, RampLength, RampDegrees(difficulty)) };
        public override Vector2[] Loops => new[] { new Vector2(LoopX, LoopZ) };

        public override EpisodeSetup Sample(ref Random random, float difficulty)
        {
            Vector2 start = Within(ref random, LoopX - 2f, LoopX + 2f, -36f, -31f);
            float heading = random.NextFloat(-1f, 1f) * Mathf.Lerp(3f, 15f, difficulty);
            return EpisodeSetup.OnFloor(start, heading, RoundTheLoop(LoopX, LoopZ).Prepend(RampEnd(LoopX, RampZ, RampLength, RampDegrees(difficulty)))
                .Append(EpisodeSetup.FloorGoal(random.NextFloat(-6f, 10f), random.NextFloat(24f, 35f))).ToArray());
        }

        /// <summary>
        /// Driving somewhere on the way: up to the loop with the ramp behind it, round the loop, or away from it. A fifth starts close to the goal.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            float kind = random.NextFloat();
            if (kind < 0.2f) return base.Practise(ref random, whole, difficulty);
            EpisodeSetup setup = kind < 0.4f ? BeforeTheLoop(ref random, LoopX, LoopZ, RampZ + RampLength + 3f)
                : kind < 0.85f ? OnTheLoop(ref random, LoopX, LoopZ) : BehindTheLoop(ref random, LoopX, LoopZ, 10f);
            setup.Goals = whole.Goals;
            setup.Reached += 1;                         // the ramp
            setup.WholeWay = whole.WholeWayTo(setup.Reached);
            return setup;
        }

        /// <summary>On the floor between a ramp and a loop, fast enough for it. Its goals are still to be set; Reached counts those on the loop.</summary>
        public static EpisodeSetup BeforeTheLoop(ref Random random, float x, float z, float from)
        {
            float at = random.NextFloat(from, z), heading = Mathf.Atan2(AlongLoop(0f).x, AlongLoop(0f).z) * Mathf.Rad2Deg * Mathf.InverseLerp(z - 8f, z, at) + random.NextFloat(-5f, 5f);
            return Driving(new Vector3(x + random.NextFloat(-0.7f, 0.7f), 0f, at), Quaternion.Euler(0f, heading, 0f), random.NextFloat(8f, 15f), 0);
        }

        /// <summary>On the track of a loop, anywhere from the bottom at the way in to the bottom at the way out.</summary>
        public static EpisodeSetup OnTheLoop(ref Random random, float x, float z)
        {
            float share = random.NextFloat();
            (Vector3 point, Vector3 inward) = OnLoop(x, z, share);
            Quaternion way = Quaternion.LookRotation(AlongLoop(share), inward);
            return Driving(point + LiftOnLoop * inward + random.NextFloat(-0.7f, 0.7f) * (way * Vector3.right), way * Quaternion.Euler(0f, random.NextFloat(-5f, 5f), 0f), random.NextFloat(9f, 15f),
                LoopChecks.Count(check => check < share));
        }

        public static EpisodeSetup BehindTheLoop(ref Random random, float x, float z, float upTo) => Driving(
            new Vector3(x + LoopShift + random.NextFloat(-1f, 1f), 0f, z + random.NextFloat(0f, upTo)), Quaternion.Euler(0f, 7.5f + random.NextFloat(-10f, 10f), 0f), random.NextFloat(5f, 15f), LoopChecks.Length);

        static EpisodeSetup Driving(Vector3 surface, Quaternion rotation, float speed, int reached) => new()
        {
            Position = surface + rotation * Vector3.up * CarSpec.RestHeight, Rotation = rotation, Velocity = speed * (rotation * Vector3.forward), Practice = true, Reached = reached,
        };
    }

    /// <summary>Roll over in the air, stick to the ceiling, drive to a marker on it, let go and land on the floor goal.</summary>
    public sealed class LevelCeiling : Level
    {
        public const string LevelId = "Ceiling";
        public const float Height = 12f;
        public const float HoldOn = 1f;                                 // s on the ceiling before the marker counts: sticking to it and driving there, not tapping it in flight
        public static readonly Vector2 HalfSize = new(14f, 25f);        // of the ceiling, along x and z

        public static Goal Marker(float x, float z) => new(new Vector3(x, Height, z), Vector3.down, GoalKind.Touch, HoldOn);
        public override string Id => LevelId;
        public override string Title => "Ceiling";
        public override string Task => "Roll over, stick to the ceiling for a second and drive to the marker, then land in the ring below";
        public override float TimeLimit => 30f;
        public override Vector2 PlatformHalfSize => new(20f, 36f);

        public override Block[] Blocks(float difficulty) => new[]
        {
            Floor(PlatformHalfSize),
            new Block(Surface.Ceiling, new Vector3(0f, Height + 0.5f, 0f), new Vector3(2f * HalfSize.x, 1f, 2f * HalfSize.y)),
        };

        public override EpisodeSetup Sample(ref Random random, float difficulty)
        {
            Vector2 start = Within(ref random, -6f, 6f, -20f, -12f);
            float ahead = random.NextFloat(6f, Mathf.Lerp(8f, 20f, difficulty));
            Goal marker = Marker(random.NextFloat(-7f, 7f), start.y + ahead);
            return EpisodeSetup.OnFloor(start, random.NextFloat(-1f, 1f) * Mathf.Lerp(5f, 30f, difficulty), marker,
                EpisodeSetup.FloorGoal(random.NextFloat(-10f, 10f), random.NextFloat(16f, 31f)));
        }

        public override bool HasPractice => true;

        const float Hanging = Height - CarSpec.RestHeight, HalfTurn = Mathf.PI, Decision = 0.06f;    // m: height of a car that stands on the ceiling

        /// <summary>A moment of a good flight, before anything unexpected happens.</summary>
        struct Moment
        {
            public Vector3 At, Velocity, Way;       // Way: where it is heading, level
            public float Turned, Spin;              // how far it has rolled over, in radians, and how fast it rolls
            public float Astray, Loose;             // degrees it may be off its heading; 0 to 1: how far everything else may be off
        }

        /// <summary>
        /// From somewhere along a good flight: climbing, rolling over on the way up, hanging from the ceiling before the marker or at it, rolling
        /// back, coming down, or close to the goal. Upside down nothing can push the car up, so the rolls are played forward from a launch that
        /// carries it to the ceiling: every start on the way up can still be saved.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            float part = random.NextFloat();
            if (part < 0.15f) return base.Practise(ref random, whole, difficulty);
            Vector3 marker = whole.Goals[0].CarTarget, way = Flat(marker - whole.Position);
            bool touched = part < 0.55f;
            Moment now = part < 0.3f ? ComingDown(ref random, marker, whole.Goal.CarTarget)
                : part < 0.45f ? RollingBack(ref random, marker, way.normalized)
                : part < 0.7f ? Hangs(ref random, marker, way, touched)
                : GoingUp(ref random, marker, way, part >= 0.8f);

            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most * now.Loose;
            Vector2 room = PlatformHalfSize - 2.3f * Vector2.one;       // a car is 2.3 m from its centre to a corner
            return new EpisodeSetup
            {
                Position = new Vector3(Mathf.Clamp(now.At.x + Off(ref random, 1.5f), -room.x, room.x), now.At.y, Mathf.Clamp(now.At.z, -room.y, room.y)),
                Rotation = Quaternion.Euler(0f, Mathf.Atan2(now.Way.x, now.Way.z) * Mathf.Rad2Deg + random.NextFloat(-1f, 1f) * now.Astray, 0f)
                    * Quaternion.Euler(Off(ref random, 8f), 0f, now.Turned * Mathf.Rad2Deg + Off(ref random, 8f)),
                Velocity = now.Velocity + new Vector3(Off(ref random, 1f), Off(ref random, 0.3f), Off(ref random, 1f)),
                Spin = new Vector3(0f, 0f, now.Spin),
                Goals = whole.Goals, Practice = true, Reached = touched ? 1 : 0, Rolled = now.Turned, WholeWay = whole.WholeWayTo(touched ? 1 : 0),
            };
        }

        static Vector3 Flat(Vector3 v) => new(v.x, 0f, v.z);

        /// <summary>Upright again after the ceiling: braking the fall, and on to the goal.</summary>
        static Moment ComingDown(ref Random random, Vector3 marker, Vector3 goal)
        {
            Vector3 way = Flat(goal - marker);
            float left = random.NextFloat(0.1f, 1f) * way.magnitude, height = 7f * random.NextFloat(0.2f, 1f) * Mathf.SmoothStep(0f, 1f, left / 12f);
            float speed = Mathf.Min(random.NextFloat(0f, 8f), Mathf.Sqrt(2f * 2.5f * left)), falling = random.NextFloat() * Mathf.Sqrt(2f * 5f * height);
            return new Moment
            {
                At = goal - way.normalized * left + Vector3.up * height, Velocity = way.normalized * speed + Vector3.down * falling, Way = way,
                Turned = 2f * HalfTurn, Astray = 30f, Loose = Mathf.Min(1f, height),
            };
        }

        /// <summary>It has touched the marker and let go: falling while it turns upright.</summary>
        static Moment RollingBack(ref Random random, Vector3 marker, Vector3 way)
        {
            var car = new FlightControl.Rolling { Height = Hanging - 0.15f, Climb = -random.NextFloat(0.3f, 1.2f), Angle = HalfTurn };
            car = FlightControl.PlayRoll(car, 2f * HalfTurn, Decision, random.NextFloat(0.8f, 1f), random.NextFloat(0f, 0.74f));
            return new Moment
            {
                At = Flat(marker) + way * random.NextFloat(-1f, 2f) + Vector3.up * car.Height, Velocity = way * random.NextFloat(0f, 5f) + Vector3.up * car.Climb, Way = way,
                Turned = car.Angle, Spin = car.Rate, Astray = 40f, Loose = 0.3f,
            };
        }

        /// <summary>Standing or driving on the ceiling: at the marker, which it has just touched, or still on the way there.</summary>
        static Moment Hangs(ref Random random, Vector3 marker, Vector3 way, bool touched)
        {
            float before = touched ? random.NextFloat(-1.2f, 1.2f) : random.NextFloat(2.2f, Mathf.Min(9f, way.magnitude));
            return new Moment { At = marker - way.normalized * before, Velocity = way.normalized * random.NextFloat(0f, 5f), Way = way, Turned = HalfTurn, Astray = 15f };
        }

        /// <summary>From take-off to the ceiling, with a launch that just carries the car there. It arrives a little before the marker.</summary>
        static Moment GoingUp(ref Random random, Vector3 marker, Vector3 way, bool rolling)
        {
            float push = random.NextFloat(6.8f, 7.8f), strength = random.NextFloat(0.65f, 0.95f), spare = random.NextFloat(0.05f, 0.5f);    // m/s^2, how hard it rolls, m
            FlightControl.Rolling start, end;
            float launch = 7f;                                      // m/s up when the roll begins
            do
            {
                launch += 0.1f;
                start = new FlightControl.Rolling { Height = CarSpec.RestHeight + launch * launch / (2f * push), Climb = launch };
                end = FlightControl.PlayRoll(start, HalfTurn, Decision, strength);
            }
            while (end.Height + Mathf.Max(0f, end.Climb) * end.Climb / (2f * CarSpec.Gravity) < Hanging + spare && launch < 12f);

            float climbing = launch / push, left = end.Seconds;     // s until the roll begins, and until the car is there
            FlightControl.Rolling car = start;
            if (rolling)
            {
                do car = FlightControl.PlayRoll(start, HalfTurn, Decision, strength, random.NextFloat() * end.Seconds);
                while (car.Height > Hanging || car.Height + FlightControl.BodyTop(car.Angle) > Height - 0.05f);
                left -= car.Seconds;
            }
            else
            {
                float t = random.NextFloat() * climbing;
                (car.Height, car.Climb) = (CarSpec.RestHeight + push * t * t / 2f, push * t);
                left += climbing - t;
            }
            float before = random.NextFloat(0f, 3f), speed = random.NextFloat(0.3f, 1f) * Mathf.Min(6f, (way.magnitude - before) / (climbing + end.Seconds));
            return new Moment
            {
                At = Flat(marker) - way.normalized * (before + speed * left) + Vector3.up * car.Height, Velocity = way.normalized * speed + Vector3.up * car.Climb, Way = way,
                Turned = car.Angle, Spin = car.Rate, Astray = 20f, Loose = 0.5f * Mathf.Clamp01(car.Height - CarSpec.RestHeight) * Mathf.Clamp01((Hanging - car.Height) / 3f),
            };
        }
    }

    /// <summary>Fly through a hole in a wall too tall to clear comfortably, then land.</summary>
    public sealed class LevelHole : Level
    {
        public const string LevelId = "Hole";
        public const float WallHeight = 13f;
        public override string Id => LevelId;
        public override string Title => "Hole";
        public override string Task => "Fly through the hole in the wall, then stop inside the ring";
        public override float TimeLimit => 25f;
        public override Vector2 PlatformHalfSize => new(18f, 34f);

        public static readonly Vector2 Middle = new(0f, 5f);
        public static Vector2 Opening(float difficulty) => new(Mathf.Lerp(9f, 3.4f, difficulty), Mathf.Lerp(6f, 2.4f, difficulty));

        public override Block[] Blocks(float difficulty) =>
            WallWithOpening(0f, 0f, 2f * PlatformHalfSize.x, WallHeight, Middle, Opening(difficulty)).Prepend(Floor(PlatformHalfSize)).ToArray();

        public override EpisodeSetup Sample(ref Random random, float difficulty) => EpisodeSetup.OnFloor(
            Within(ref random, -11f, 11f, -30f, -18f), random.NextFloat(-1f, 1f) * Mathf.Lerp(10f, 50f, difficulty),
            Goal.Gate(new Vector3(Middle.x, Middle.y, 0f), 0f, Opening(difficulty), Vector3.up), EpisodeSetup.FloorGoal(random.NextFloat(-12f, 12f), random.NextFloat(12f, 30f)));

        public override bool HasPractice => true;

        /// <summary>
        /// From somewhere along a good flight: a fifth close to the goal, a quarter coming down behind the wall, a quarter in the hole or just before
        /// it, the rest climbing up to it. The closer to the hole, the better it is lined up: nobody could still correct a large mistake there.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            float kind = random.NextFloat();
            if (kind < 0.2f) return base.Practise(ref random, whole, difficulty);
            const float runUp = 18f, straight = 5f, behind = 3f;     // m before the wall where the climb begins, and where the flight is level and straight
            const float braking = 2.5f, steepest = 4f;               // m/s^2 before the goal, m/s up or down
            Vector3 from = whole.Position, to = whole.Goal.CarTarget, hole = new(Middle.x, Middle.y - CarSpec.Middle, 0f);
            float z = kind < 0.45f ? random.NextFloat(behind, to.z) : kind < 0.7f ? random.NextFloat(-straight, behind) : random.NextFloat(-runUp, -straight);

            // 0 at the start or at the goal, 1 at the height of the hole and in line with it
            float There(float at) => at < 0f ? Mathf.InverseLerp(-runUp, -straight, at) : Mathf.InverseLerp(to.z, behind, at);
            Vector3 Path(float at)
            {
                Vector3 end = at < 0f ? from : to;
                float sideways = at < 0f ? Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(from.z, -straight, at)) : There(at);     // no drift is left in front of the hole
                return new Vector3(Mathf.Lerp(end.x, hole.x, sideways), Mathf.Lerp(end.y, hole.y, Mathf.SmoothStep(0f, 1f, There(at))), at);
            }
            Vector3 direction = Path(z + 0.1f) - Path(z - 0.1f);
            direction /= new Vector2(direction.x, direction.z).magnitude;
            float left = Mathf.Max(0f, new Vector2(to.x - Path(z).x, to.z - z).magnitude);
            Vector3 velocity = Mathf.Min(random.NextFloat(4f, 9f), Mathf.Sqrt(2f * braking * left)) * direction;
            velocity *= Mathf.Min(1f, steepest / Mathf.Max(1e-3f, Mathf.Abs(velocity.y)));

            // Nothing goes to plan in the air. In the hole, on the floor and at the goal there is less room for surprises.
            const float keep = 0.25f;                                // m between the car and the edge of the hole
            float height = Path(z).y - CarSpec.RestHeight, away = Mathf.InverseLerp(behind, 10f, Mathf.Abs(z)), loose = Mathf.Min(1f, height / 2f, left / 6f);
            Vector2 room = Opening(difficulty) / 2f - new Vector2(CarSpec.HalfWidth + keep, CarSpec.HalfHeight + keep);
            float Most(float free, float inTheHole) => Mathf.Lerp(Mathf.Min(free, inTheHole), free, away * away) * loose;      // at most half of the height is given away
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most;
            Vector3 position = Path(z) + new Vector3(Off(ref random, Most(2f, room.x)), Off(ref random, Most(1f, room.y)), 0f);
            float side = PlatformHalfSize.x - 2.3f, turn = Most(25f, 4f), tilt = Most(15f, 4f), drift = Most(1.5f, 0.4f);
            int reached = z >= 0f ? 1 : 0;
            return new EpisodeSetup
            {
                Position = new Vector3(Mathf.Clamp(position.x, -side, side), position.y, z),
                Rotation = Quaternion.Euler(0f, Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg + Off(ref random, turn), 0f) * Quaternion.Euler(Off(ref random, tilt), 0f, Off(ref random, tilt)),
                Velocity = velocity + new Vector3(Off(ref random, drift), Off(ref random, drift), Off(ref random, drift)),
                Goals = whole.Goals, Practice = true, Reached = reached, WholeWay = whole.WholeWayTo(reached),
            };
        }
    }

    /// <summary>A slot in the wall instead of a hole, narrower than the car is wide. Only a car on its side fits.</summary>
    public sealed class LevelSlot : Level
    {
        public const string LevelId = "Slot";
        public override string Id => LevelId;
        public override string Title => "Slot";
        public override string Task => "Roll onto your side to slip through the narrow slot, then stop inside the ring";
        public override float TimeLimit => 25f;
        public override Vector2 PlatformHalfSize => new(18f, 34f);

        // High up, because a car on its side falls, and it needs room to catch itself behind the wall. Too narrow for an upright car (1.86 m) from the beginning.
        public static readonly Vector2 Middle = new(0f, 7f);
        public static Vector2 Opening(float difficulty) => new(Mathf.Lerp(1.8f, 1.6f, difficulty), Mathf.Lerp(7f, 5f, difficulty));

        public override Block[] Blocks(float difficulty) =>
            WallWithOpening(0f, 0f, 2f * PlatformHalfSize.x, LevelHole.WallHeight, Middle, Opening(difficulty)).Prepend(Floor(PlatformHalfSize)).ToArray();

        public override EpisodeSetup Sample(ref Random random, float difficulty) => EpisodeSetup.OnFloor(
            Within(ref random, -9f, 9f, -30f, -18f), random.NextFloat(-1f, 1f) * Mathf.Lerp(5f, 40f, difficulty),
            Goal.Gate(new Vector3(Middle.x, Middle.y, 0f), 0f, Opening(difficulty), Vector3.right), EpisodeSetup.FloorGoal(random.NextFloat(-12f, 12f), random.NextFloat(12f, 30f)));

        public override bool HasPractice => true;

        /// <summary>
        /// From somewhere along a good flight: a fifth close to the goal, a sixth coming down behind the wall, a third lying down, in the slot or getting
        /// up again, and the rest on the run at the wall. On its side a car can only push itself to the right, so what it gets wrong is on the left.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            float kind = random.NextFloat();
            if (kind < 0.2f) return base.Practise(ref random, whole, difficulty);
            const float clear = 2.75f, boost = 7.6f;                  // m from the wall at which no part of the car is in the slot; m/s^2 up at the end of the run
            float speed = random.NextFloat(8f, 10f), climb = random.NextFloat(6f, 7f), onSide = 2f * clear / speed;
            List<KnifeEdge.Moment> path = KnifeEdge.Play(climb, onSide);
            (int from, int to) = KnifeEdge.Lying(path, onSide);
            KnifeEdge.Moment inside = path[(from + to) / 2], now;
            float highest = path.Skip(from).Take(to - from + 1).Max(m => m.Y), lowest = Mathf.Min(path[from].Y, path[to].Y);
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most;

            if (kind < 0.37f) return Descent(ref random, whole);
            float rough = 0f;                                         // 0 where nothing may go wrong any more, 1 far from the wall
            if (kind < 0.7f) now = path[random.NextInt(0, path.Count)];
            else
            {
                // Before it lies down: shooting up, and before that the run at the height it shoots up from
                float before = random.NextFloat(0f, 2.4f), rising = Mathf.Min(before, climb / boost);
                now = new KnifeEdge.Moment { Seconds = -before, SpeedY = climb - boost * rising, Y = -climb * rising + 0.5f * boost * rising * rising };
                rough = Mathf.Pow(Mathf.Clamp01((before - 0.3f) / 1.8f), 2f);
            }
            float seconds = now.Seconds - inside.Seconds, z = seconds * speed, left = random.NextFloat(0f, 1f) * Mathf.InverseLerp(-clear, -2f * clear, z);
            var position = new Vector3(Middle.x - CarSpec.Middle + now.X - inside.X - inside.SpeedX * seconds, Middle.y + now.Y - (highest + lowest) / 2f, z);
            position += new Vector3(-0.2f * left + Off(ref random, 0.05f + rough), Off(ref random, 0.2f + 0.3f * rough), 0f);
            position.y = Mathf.Max(position.y, CarSpec.RestHeight + 0.6f);
            var velocity = new Vector3(now.SpeedX - inside.SpeedX - 0.4f * left, now.SpeedY, speed * (1f - 0.4f * rough * random.NextFloat()));
            velocity += new Vector3(Off(ref random, 0.1f + rough), Off(ref random, 0.2f + 0.3f * rough), 0f);
            float tilt = 3f + 7f * rough;
            int reached = z >= 0f ? 1 : 0;
            return new EpisodeSetup
            {
                Position = position,
                Rotation = Quaternion.Euler(Off(ref random, tilt), Off(ref random, tilt), -now.Angle * Mathf.Rad2Deg + Off(ref random, tilt)),
                Velocity = velocity, Spin = new Vector3(0f, 0f, -now.Rate),
                Goals = whole.Goals, Practice = true, Reached = reached, WholeWay = whole.WholeWayTo(reached),
            };
        }

        /// <summary>Upright again behind the wall, still falling fast or already on the way to the goal.</summary>
        EpisodeSetup Descent(ref Random random, in EpisodeSetup whole)
        {
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most;
            Vector3 to = whole.Goal.CarTarget, from = new(0f, 5f, 7f);
            float share = random.NextFloat(), height = Mathf.Lerp(from.y, 1f, share), side = PlatformHalfSize.x - 2.3f;
            Vector3 way = to - from, position = from + share * way;
            way.y = 0f;
            float left = Mathf.Max(0f, (1f - share) * way.magnitude);
            Vector3 level = Mathf.Min(random.NextFloat(3f, 9f), Mathf.Sqrt(2f * 2.5f * left)) * way.normalized;
            return new EpisodeSetup
            {
                Position = new Vector3(Mathf.Clamp(position.x + Off(ref random, 1.5f), -side, side), CarSpec.RestHeight + height + Off(ref random, 0.4f), Mathf.Min(position.z, PlatformHalfSize.y - 2.3f)),
                Rotation = Quaternion.Euler(0f, Mathf.Lerp(0f, Mathf.Atan2(way.x, way.z) * Mathf.Rad2Deg, share) + Off(ref random, 20f), 0f) * Quaternion.Euler(Off(ref random, 10f), 0f, Off(ref random, 10f)),
                Velocity = level + Vector3.down * random.NextFloat(0f, Mathf.Sqrt(2f * 5f * Mathf.Max(0f, height - 0.8f))),
                Goals = whole.Goals, Practice = true, Reached = 1, WholeWay = whole.WholeWayTo(1),
            };
        }
    }

    /// <summary>A full car park with one free bay, boxed in from all sides. The whole car has to stand between its lines.</summary>
    public sealed class LevelCarPark : Level
    {
        public const string LevelId = "CarPark";
        public const int Bays = 11, Free = 6, FreeRow = 1;
        public static readonly float[] Rows = { 2f, 8f, 18f, 24f };
        public override string Id => LevelId;
        public override string Title => "Car park";
        public override string Task => "Fly over the parked cars and land in the one free bay, with the whole car between its lines";
        public override float TimeLimit => 25f;
        public override Vector2 PlatformHalfSize => new(16f, 32f);    // as wide as the rows: nobody can drive round them

        public override Block[] Blocks(float difficulty) => new[] { Floor(PlatformHalfSize) };

        /// <summary>How much further away from the free bay the cars beside it stand, in m. At first it looks like three free bays side by side.</summary>
        public static float Apart(float difficulty) => (1f - difficulty) * BayWidth;

        // The row in front is always full, so there is never a way in on wheels.
        public override Vehicle[] Vehicles(float difficulty) =>
            Rows.SelectMany((z, row) => row == FreeRow ? ParkedRow(0f, z, Bays, Free, Apart(difficulty)) : ParkedRow(0f, z, Bays)).ToArray();

        public override IEnumerable<Rect> PaintedLines => Rows.SelectMany(z => BayLines(0f, z, Bays));

        public override EpisodeSetup Sample(ref Random random, float difficulty) => EpisodeSetup.OnFloor(
            Within(ref random, -12f, 12f, -28f, -12f), random.NextFloat(-1f, 1f) * Mathf.Lerp(10f, 50f, difficulty), FreeBay(0f, Rows[FreeRow], Bays, Free));

        public override bool HasPractice => true;

        /// <summary>
        /// From somewhere along a good flight: a quarter in the bay or just above its floor, a third coming down to it, a fifth above the row in front
        /// of it, the rest climbing up to that. The lower it is between the parked cars, the better it is lined up.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            const float cruise = 3.2f, arrive = 10f, runUp = 22f;    // m above where it stands on the floor; m from the bay where the climb ends and where it begins
            const float roofs = 1.5f, braking = 2.5f;                // m of height that clear the parked cars; m/s^2
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most;
            float kind = random.NextFloat();
            Vector3 bay = whole.Goal.CarTarget, way = bay - whole.Position, position, velocity;
            way.y = 0f;
            float turned = Mathf.Atan2(way.x, way.z) * Mathf.Rad2Deg, turn, tilt;
            if (kind < 0.25f)
            {
                float far = random.NextFloat(), drift = random.NextFloat(2f * Mathf.PI);    // far = 0: parked
                position = bay + new Vector3(Off(ref random, 0.5f * far), 0.5f * far * far, Off(ref random, 1.2f * far));
                velocity = 1.5f * far * new Vector3(Mathf.Cos(drift), 0f, Mathf.Sin(drift));
                (turned, turn, tilt) = (0f, 8f * far, 6f * far * far);
            }
            else if (kind < 0.58f)
            {
                float high = random.NextFloat(), height = Mathf.Lerp(0.3f, cruise, high), loose = Mathf.InverseLerp(roofs, cruise, height);    // 0 between the parked cars, 1 well above them
                position = bay + new Vector3(Off(ref random, 0.4f + 1.4f * loose), height, Off(ref random, 0.8f + 1.4f * loose));
                velocity = new Vector3(Off(ref random, 0.3f + 1.5f * loose), -random.NextFloat() * Mathf.Min(3.5f, Mathf.Sqrt(2f * 4f * height)), Off(ref random, 0.4f + 2f * loose));
                (turned, turn, tilt) = (0f, 6f + 24f * loose, 4f + 8f * loose);
            }
            else
            {
                float left = kind < 0.78f ? random.NextFloat(2f, arrive) : random.NextFloat(arrive, Mathf.Min(runUp, way.magnitude)), up = Mathf.InverseLerp(runUp, arrive, left);
                Vector3 there = way.normalized;
                position = bay - left * there + Vector3.Cross(Vector3.up, there) * Off(ref random, 0.15f * left);
                position.y = CarSpec.RestHeight + Mathf.Lerp(0.6f, cruise, Mathf.SmoothStep(0f, 1f, up)) + Off(ref random, 0.4f + 0.3f * up);
                velocity = Mathf.Min(random.NextFloat(4f, 9f), Mathf.Sqrt(2f * braking * left)) * there
                    + new Vector3(Off(ref random, 1f), up < 1f ? random.NextFloat(0f, 4f) : Off(ref random, 1f), Off(ref random, 1f));
                (turn, tilt) = (20f, 10f);
            }
            float side = PlatformHalfSize.x - 2.3f;
            position.x = Mathf.Clamp(position.x, -side, side);
            return new EpisodeSetup
            {
                Position = position,
                Rotation = Quaternion.Euler(0f, turned + Off(ref random, turn), 0f) * Quaternion.Euler(Off(ref random, tilt), 0f, Off(ref random, tilt)),
                Velocity = velocity, Goals = whole.Goals, Practice = true, WholeWay = whole.WholeWayTo(0),
            };
        }
    }

    /// <summary>
    /// A narrow road with a slow truck ahead and a bus coming the other way. Overtaking counts only above the truck, in a band above its roof: a gate
    /// that rides on it. Beside it, too high above it or behind it the car gets nowhere.
    /// </summary>
    public sealed class LevelTraffic : Level
    {
        public const string LevelId = "Traffic";
        public const float Lane = 2.3f, Band = 4.5f;      // m from the middle of the road to that of a lane; m of height above the truck's roof that count
        public const int Truck = 1, Bus = 2;              // their numbers in the traffic
        const float Latest = 1.5f;                        // s that the traffic is on its way at most when the car starts
        public override string Id => LevelId;
        public override string Title => "Traffic";
        public override string Task => "Fly over the truck, not too high, keep clear of the bus, and stop inside the ring on the road ahead";
        public override float TimeLimit => 15f;
        public override Vector2 PlatformHalfSize => new(4.8f, 50f);

        public override Block[] Blocks(float difficulty) => new[] { Floor(PlatformHalfSize) };

        static readonly Vehicle TheTruck = new(VehicleKind.Truck, new Vector3(Lane, 0f, -26f), 0f, 4f);
        public static readonly float Roof = TheTruck.Boxes.Max(b => b.max.y), Nose = TheTruck.Boxes.Max(b => b.max.z), Tail = TheTruck.Boxes.Min(b => b.min.z);

        public override Vehicle[] Vehicles(float difficulty) => new[] { TheTruck, new Vehicle(VehicleKind.Bus, new Vector3(-Lane, 0f, 44f), 180f, Mathf.Lerp(6f, 10f, difficulty)) };

        // A dashed line in the middle and one along each side
        public override IEnumerable<Rect> PaintedLines => Enumerable.Range(0, 17).Select(i => new Rect(-0.08f, -49.5f + 6f * i, 0.16f, 3f))
            .Concat(new[] { -1f, 1f }.Select(side => new Rect(side * 4.55f - 0.08f, -PlatformHalfSize.y, 0.16f, 2f * PlatformHalfSize.y)));

        // The truck reaches the ring after 11 seconds at the earliest. By then the car has to be done.
        public override EpisodeSetup Sample(ref Random random, float difficulty)
        {
            float driven = random.NextFloat(0f, Latest);
            Vector3 truck = TrafficAt(TheTruck, driven);
            Goal over = Goal.Gate(truck + (Roof + Band / 2f) * Vector3.up, 0f, new Vector2(TheTruck.Boxes.Max(b => b.size.x), Band), Vector3.up).RidingOn(Truck, truck);
            EpisodeSetup setup = EpisodeSetup.OnFloor(Within(ref random, Lane - 0.4f, Lane + 0.4f, -46f, -42f), random.NextFloat(-1f, 1f) * Mathf.Lerp(3f, 10f, difficulty),
                over, EpisodeSetup.FloorGoal(Lane, random.NextFloat(30f, 42f)));
            setup.TrafficTime = driven;
            return setup;
        }

        public override bool HasPractice => true;

        /// <summary>
        /// From somewhere along a good flight, with the traffic where it would be by then: a fifth close to the ring, a quarter on the way down to it, a
        /// quarter above the truck, the rest climbing up behind it.
        /// </summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            const float pace = 11f, height = 1.5f, clear = 8.5f;    // m/s; m above the truck's roof; m from its middle where the car is neither above nor close to it
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most;
            float kind = random.NextFloat(), seconds = whole.TrafficTime, over = Roof + height;
            Vector3 goal = whole.Goal.CarTarget, position;
            if (kind < 0.2f)
            {
                EpisodeSetup end = whole.CloseToTheEnd(ref random, PlatformHalfSize);
                end.TrafficTime = seconds + (goal.z - whole.Position.z) / pace;
                return end;
            }
            float speed, climb = 0f, loose = 1f;                    // loose: 0 where little may go wrong any more
            int reached = 1;
            if (kind < 0.45f)
            {
                seconds += random.NextFloat(3f, 5f);
                float left = random.NextFloat(1f, goal.z - TrafficAt(TheTruck, seconds).z - clear);
                loose = Mathf.InverseLerp(0f, 10f, left);
                position = new Vector3(Lane, Mathf.Min(over, CarSpec.RestHeight + 0.5f + 0.4f * left), goal.z - left);
                speed = Mathf.Min(random.NextFloat(6f, 13f), Mathf.Sqrt(2f * 2.5f * left));
                climb = -random.NextFloat() * Mathf.Min(3f, 0.4f * speed);
            }
            else if (kind < 0.7f)
            {
                seconds += random.NextFloat(1.5f, 3.5f);
                float ahead = random.NextFloat(-clear, clear);
                position = new Vector3(Lane, over, TrafficAt(TheTruck, seconds).z + ahead);
                speed = random.NextFloat(8f, 13f);
                reached = ahead >= 0f ? 1 : 0;
            }
            else
            {
                float share = random.NextFloat();
                seconds += 2f * share;
                position = new Vector3(Lane, Mathf.Lerp(CarSpec.RestHeight + 0.6f, over, Mathf.SmoothStep(0f, 1f, share)), Mathf.Lerp(whole.Position.z, TrafficAt(TheTruck, seconds).z - clear, share));
                speed = Mathf.Lerp(4f, pace, share) * random.NextFloat(0.7f, 1.2f);
                climb = random.NextFloat() * 4f * Mathf.Sin(Mathf.PI * share);
                reached = 0;
            }
            position += new Vector3(Off(ref random, 0.2f + 0.4f * loose), Off(ref random, 0.4f * loose), 0f);
            return new EpisodeSetup
            {
                Position = position,
                Rotation = Quaternion.Euler(0f, Off(ref random, 3f + 9f * loose), 0f) * Quaternion.Euler(Off(ref random, 2f + 8f * loose), 0f, Off(ref random, 2f + 8f * loose)),
                Velocity = new Vector3(Off(ref random, 0.8f * loose), climb, speed),
                Goals = whole.Goals, Practice = true, Reached = reached, WholeWay = whole.WholeWayTo(reached), TrafficTime = seconds,
            };
        }
    }

    /// <summary>
    /// Not a training level. A long platform with a wall across it and a ceiling over its far end, where the
    /// scripted manoeuvres prove what the car can physically do, and where a person can practise.
    /// </summary>
    public sealed class ProvingGround : Level
    {
        public const string LevelId = "Proving";
        public const float WallZ = -10f, WallHeight = 4f, WallThickness = 1f;
        public const float CeilingHeight = 12f, CeilingZ = 27f, CeilingHalfSize = 13f;

        public override string Id => LevelId;
        public override string Title => "Free practice";
        public override string Task => "No goal: jump the wall, or roll over and stick to the ceiling behind it";
        public override float TimeLimit => 600f;
        public override Vector2 PlatformHalfSize => new(20f, 42f);

        public override Block[] Blocks(float difficulty) => new[]
        {
            Floor(PlatformHalfSize),
            new Block(Surface.Wall, new Vector3(0f, WallHeight / 2f, WallZ), new Vector3(40f, WallHeight, WallThickness)),
            new Block(Surface.Ceiling, new Vector3(0f, CeilingHeight + 0.5f, CeilingZ),
                new Vector3(2f * CeilingHalfSize, 1f, 2f * CeilingHalfSize)),
        };

        public override EpisodeSetup Sample(ref Random random, float difficulty) => EpisodeSetup.OnFloor(
            new Vector2(random.NextFloat(-6f, 6f), random.NextFloat(-36f, -32f)), random.NextFloat(-10f, 10f),
            new Vector2(random.NextFloat(-6f, 6f), random.NextFloat(0f, 6f)));
    }
}
