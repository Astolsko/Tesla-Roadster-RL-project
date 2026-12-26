using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL
{
    public enum Surface { Platform, Wall, Ceiling, Pillar, Ramp }

    /// <summary>One static box of level geometry, in arena coordinates.</summary>
    public readonly struct Block
    {
        public readonly Surface Surface;
        public readonly Vector3 Centre, Size;
        public readonly Quaternion Rotation;

        public Block(Surface surface, Vector3 centre, Vector3 size, Quaternion? rotation = null)
        {
            Surface = surface;
            Centre = centre;
            Size = size;
            Rotation = rotation ?? Quaternion.identity;
        }
    }

    /// <summary>A wall from one side of the platform to the other. The car has to get over it.</summary>
    public readonly struct Barrier
    {
        public readonly float Z, Height;

        public Barrier(float z, float height)
        {
            Z = z;
            Height = height;
        }
    }

    public enum VehicleKind { ParkedCar, Truck, Bus }

    /// <summary>A vehicle that is an obstacle. It stands still, or drives straight on and comes back at the other end of the road.</summary>
    public readonly struct Vehicle
    {
        public readonly VehicleKind Kind;
        public readonly Vector3 Start;
        public readonly float Heading, Speed;    // degrees, m/s

        public Vehicle(VehicleKind kind, Vector3 start, float heading, float speed = 0f)
        {
            Kind = kind;
            Start = start;
            Heading = heading;
            Speed = speed;
        }

        /// <summary>What it collides with, standing on the ground at its own origin.</summary>
        public Bounds[] Boxes => Kind switch
        {
            VehicleKind.Truck => new[]    // load, then cab
            {
                new Bounds(new Vector3(0f, 1.9f, -1.2f), new Vector3(2.5f, 3.2f, 7.6f)), new Bounds(new Vector3(0f, 1.6f, 3.8f), new Vector3(2.4f, 2.6f, 2.4f)),
            },
            VehicleKind.Bus => new[] { new Bounds(new Vector3(0f, 1.7f, 0f), new Vector3(2.5f, 3f, 11f)) },
            _ => ParkedBoxes,
        };

        static readonly Bounds[] ParkedBoxes = Array.ConvertAll(CarSpec.BodyBoxes, b => new Bounds(b.center + Vector3.up * CarSpec.RestHeight, b.size));
    }

    /// <summary>The middle of a small arena within a big one, and the direction in which its z points, in degrees. By default the big one itself.</summary>
    public readonly struct Place
    {
        public readonly Vector3 Middle;
        public readonly float Heading;

        public Place(Vector3 middle, float heading) => (Middle, Heading) = (middle, heading);

        public Quaternion Turn => Quaternion.Euler(0f, Heading, 0f);

        /// <summary>A point of the big arena, in the axes of the small one. And the other way round.</summary>
        public Vector3 Inside(Vector3 point) => Quaternion.Inverse(Turn) * (point - Middle);
        public Vector3 Outside(Vector3 point) => Middle + Turn * point;
    }

    public enum GoalKind
    {
        Park,     // stop on it and stay: the only kind that ends an episode with success
        Touch,    // reach it with the wheels on the surface, on some levels only after holding on to that surface for a while
        Gate,     // pass through an opening
    }

    /// <summary>Something to reach. The normal is where the car's roof should point there: up on a floor, down on a ceiling, sideways in a slot.</summary>
    public readonly struct Goal
    {
        public readonly GoalKind Kind;
        public readonly Vector3 Point, Normal;
        public readonly Quaternion Facing;      // gates: z is the way through; bays: z is along them
        public readonly Vector2 Opening;        // gates only: width and height
        public readonly float Hold;             // to touch only: s that the car must have held on to the surface without a break
        public readonly Vector2 Lines;          // bays only: width and length between the lines
        public readonly int Carrier;            // a goal that rides on a vehicle: its number among the moving ones, from 1 on; 0 stands still
        public readonly Vector3 OnCarrier;      // and where it is from the middle of that vehicle

        public Goal(Vector3 point, Vector3 normal, GoalKind kind = GoalKind.Park, float hold = 0f) : this(kind, point, normal, Quaternion.identity, hold: hold) { }

        Goal(GoalKind kind, Vector3 point, Vector3 normal, Quaternion facing, Vector2 opening = default, float hold = 0f, Vector2 lines = default, int carrier = 0, Vector3 onCarrier = default)
        {
            (Kind, Point, Normal, Facing, Opening, Hold, Lines, Carrier, OnCarrier) = (kind, point, normal, facing, opening, hold, lines, carrier, onCarrier);
        }

        public static Goal Gate(Vector3 centre, float headingDegrees, Vector2 opening, Vector3 roofTowards) =>
            new(GoalKind.Gate, centre, roofTowards, Quaternion.Euler(0f, headingDegrees, 0f), opening);

        /// <summary>A parking bay on the floor. Parked is only who stands between its lines with the whole car, either way round.</summary>
        public static Goal Bay(Vector3 centre, float headingDegrees, Vector2 lines) =>
            new(GoalKind.Park, centre, Vector3.up, Quaternion.Euler(0f, headingDegrees, 0f), lines: lines);

        /// <summary>The same goal, but it rides on the moving vehicle with this number (from 1 on), which is at the given place now.</summary>
        public Goal RidingOn(int vehicle, Vector3 vehicleAt) => new(Kind, Point, Normal, Facing, Opening, Hold, Lines, vehicle, Point - vehicleAt);

        public Goal Moved(Vector3 by) => new(Kind, Point + by, Normal, Facing, Opening, Hold, Lines, Carrier, OnCarrier);

        /// <summary>The same goal in the axes of a small arena.</summary>
        public Goal SeenFrom(in Place place)
        {
            Quaternion turn = Quaternion.Inverse(place.Turn);
            return new Goal(Kind, place.Inside(Point), turn * Normal, turn * Facing, Opening, Hold, Lines, Carrier, turn * OnCarrier);
        }

        public bool IsBay => Lines != Vector2.zero;

        /// <summary>Whether no part of the car sticks out over the lines of the bay. A goal without lines has no such limit.</summary>
        public bool HasBetweenItsLines(in CarState car)
        {
            if (!IsBay) return true;
            Quaternion turn = Quaternion.Inverse(Facing);
            Vector3 off = turn * (car.Position - Point), nose = turn * car.Forward, side = turn * car.Right;
            return Mathf.Abs(off.x) + CarSpec.HalfLength * Mathf.Abs(nose.x) + CarSpec.HalfWidth * Mathf.Abs(side.x) <= Lines.x / 2f
                && Mathf.Abs(off.z) + CarSpec.HalfLength * Mathf.Abs(nose.z) + CarSpec.HalfWidth * Mathf.Abs(side.z) <= Lines.y / 2f;
        }

        /// <summary>Where the car's origin should go: the middle of a gate, or parked exactly on the spot.</summary>
        public Vector3 CarTarget => Kind == GoalKind.Gate ? Point : Point + Normal * CarSpec.RestHeight;

        /// <summary>As CarTarget, but for a wide gate the nearest place to go through, not always its middle.</summary>
        public Vector3 TargetFrom(Vector3 car)
        {
            if (Kind != GoalKind.Gate) return CarTarget;
            const float room = 1.3f;    // m to keep from the sides
            Vector3 off = Quaternion.Inverse(Facing) * (car - Point);
            float x = Mathf.Max(0f, Opening.x / 2f - room), y = Mathf.Max(0f, Opening.y / 2f - room);
            return Point + Facing * new Vector3(Mathf.Clamp(off.x, -x, x), Mathf.Clamp(off.y, -y, y), 0f);
        }
    }

    /// <summary>Everything that is randomised at the start of an episode, in arena coordinates.</summary>
    public struct EpisodeSetup
    {
        public Vector3 Position, Velocity;
        public Quaternion Rotation;
        public Goal[] Goals;    // to be reached in this order; the last one is for parking
        public Vector3 Spin;    // in the car's frame, rad/s
        public bool Practice;   // starts further on; only ever in training
        public int Reached;     // for practice: how many of the goals the car has already reached
        public float Rolled;    // for practice: how far the car has already turned over on its way, in radians
        public float WholeWay;  // for practice: how far it would usually have come to the goal it is after, in m
        public float TrafficTime;       // s that the traffic has already been on its way

        public readonly Goal Goal => Goals[^1];

        const float PracticeRadius = 4f, PracticeHeight = 0.5f, PracticeSpeed = 3f, PracticeTilt = 15f;

        /// <summary>
        /// The same episode from close to its end: somewhere between standing still on the last goal and four metres off it, moving and
        /// just above the ground. A car can only learn that parking pays once it has parked by luck, and here luck has its best chance.
        /// </summary>
        public readonly EpisodeSetup CloseToTheEnd(ref Random random, Vector2 platformHalfSize)
        {
            float far = random.NextFloat(), way = random.NextFloat(2f * Mathf.PI), drift = random.NextFloat(2f * Mathf.PI);    // far = 0: parked
            Vector3 target = Goal.CarTarget;
            Vector2 room = platformHalfSize - 2.3f * Vector2.one;    // a car is 2.3 m from its centre to a corner
            return new EpisodeSetup
            {
                Position = new Vector3(Mathf.Clamp(target.x + PracticeRadius * far * Mathf.Cos(way), -room.x, room.x), target.y + PracticeHeight * far * far,
                    Mathf.Clamp(target.z + PracticeRadius * far * Mathf.Sin(way), -room.y, room.y)),
                Rotation = Quaternion.Euler(0f, random.NextFloat(-180f, 180f), 0f)
                    * Quaternion.Euler(random.NextFloat(-1f, 1f) * PracticeTilt * far * far, 0f, random.NextFloat(-1f, 1f) * PracticeTilt * far * far),
                Velocity = PracticeSpeed * far * new Vector3(Mathf.Cos(drift), 0f, Mathf.Sin(drift)),
                Goals = Goals, Practice = true, Reached = Goals.Length - 1, WholeWay = WholeWayTo(Goals.Length - 1), TrafficTime = TrafficTime,
            };
        }

        /// <summary>How far it usually is to a goal: from the start, or from the goal before.</summary>
        public readonly float WholeWayTo(int goal) => Vector3.Distance(goal > 0 ? Goals[goal - 1].Point : Position, Goals[goal].CarTarget);

        public static EpisodeSetup OnFloor(Vector2 xz, float headingDegrees, params Goal[] goals) => new()
        {
            Position = new Vector3(xz.x, CarSpec.RestHeight, xz.y),
            Rotation = Quaternion.Euler(0f, headingDegrees, 0f),
            Goals = goals,
        };

        public static EpisodeSetup OnFloor(Vector2 xz, float headingDegrees, Vector2 goalXz) => OnFloor(xz, headingDegrees, FloorGoal(goalXz.x, goalXz.y));

        public static Goal FloorGoal(float x, float z) => new(new Vector3(x, 0f, z), Vector3.up);
    }

    /// <summary>A task: its geometry, its time limit and how an episode starts. The floor is always at height 0.</summary>
    public abstract class Level
    {
        public abstract string Id { get; }
        public abstract string Title { get; }                    // one or two words, for menus
        public abstract string Task { get; }                     // what to do, for a person
        public abstract float TimeLimit { get; }                 // seconds
        public abstract Vector2 PlatformHalfSize { get; }        // m along x and z; at most 50, the range of the brain's position input

        /// <summary>The boxes to build. Difficulty runs from 0 (easy) to 1 (hardest).</summary>
        public abstract Block[] Blocks(float difficulty);

        /// <summary>Loops to drive round: x and z of the middle of the way in. See LoopTrack.</summary>
        public virtual Vector2[] Loops => Array.Empty<Vector2>();
        public virtual Vehicle[] Vehicles(float difficulty) => Array.Empty<Vehicle>();

        /// <summary>White lines on the floor, as rectangles seen from above. They are only to be looked at.</summary>
        public virtual IEnumerable<Rect> PaintedLines => Array.Empty<Rect>();

        /// <summary>Whether anything moves here. Then a car needs a road of its own, or the traffic would be anywhere when it starts.</summary>
        public bool HasTraffic => Array.Exists(Vehicles(1f), v => v.Speed > 0f);

        /// <summary>Where a vehicle is after driving for so many seconds. At the end of the platform it comes back at the other end.</summary>
        public Vector3 TrafficAt(in Vehicle vehicle, float seconds)
        {
            float half = PlatformHalfSize.y, z = vehicle.Start.z + Mathf.Cos(vehicle.Heading * Mathf.Deg2Rad) * vehicle.Speed * seconds;
            return new Vector3(vehicle.Start.x, vehicle.Start.y, Mathf.Repeat(z + half, 2f * half) - half);
        }

        /// <summary>Same seed and difficulty, same episode.</summary>
        public abstract EpisodeSetup Sample(ref Random random, float difficulty);

        /// <summary>The wall across the platform, if the level has one. Some rewards depend on where the car is relative to it.</summary>
        public virtual Barrier? WallAcross(float difficulty) => null;

        /// <summary>Whether parking counts only after a full roll in the flight over the wall.</summary>
        public virtual bool NeedsRoll => false;

        /// <summary>
        /// From where a car on its way to this goal measures its place and its direction. On most levels that is always the middle of the arena. On the
        /// course every obstacle is seen as if it stood in a small arena of its own, just as on the level that teaches it.
        /// </summary>
        public virtual Place MeasuredFrom(int goal) => default;

        /// <summary>What share of the pay for getting closer falls to the way to this goal. Usually every one is worth the same.</summary>
        public virtual float ShareOf(int goal, int goals) => 1f / goals;

        /// <summary>The goals with which an obstacle is done, on a level with several obstacles in a row.</summary>
        public virtual IReadOnlyList<int> Checkpoints => Array.Empty<int>();

        /// <summary>These obstacles by name, each with the last of its goals: whoever has reached that one is past it.</summary>
        public virtual IReadOnlyList<(string name, int goal)> Parts => Array.Empty<(string, int)>();

        /// <summary>From where a crowd is watched here: the point that the camera looks at, its direction and how far away it is. Nothing: from where the whole platform is in the picture.</summary>
        public virtual (Vector3 at, float yaw, float pitch, float distance)? Overview => null;

        /// <summary>Whether training may let some episodes start further on.</summary>
        public virtual bool HasPractice => false;

        /// <summary>
        /// The same episode from further on. What a car never manages by luck it cannot learn, and from here luck has a better chance.
        /// This version needs a last goal on the floor with nothing standing near it.
        /// </summary>
        public virtual EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty) => whole.CloseToTheEnd(ref random, PlatformHalfSize);

        // Further out than this, in any direction, counts as a fall.
        public const float FallBelow = -4f, Ceiling = 40f, Overhang = 12f;

        /// <summary>Every place a person can visit, in teaching order.</summary>
        public static readonly string[] Ids =
        {
            LevelDrive.LevelId, LevelZigzag.LevelId, LevelWall.LevelId, LevelRoll.LevelId, LevelLoop.LevelId, LevelCeiling.LevelId,
            LevelHole.LevelId, LevelSlot.LevelId, LevelCarPark.LevelId, LevelTraffic.LevelId, LevelCourse.LevelId, ProvingGround.LevelId,
        };

        public static Level Create(string id) => id switch
        {
            LevelDrive.LevelId => new LevelDrive(),
            LevelZigzag.LevelId => new LevelZigzag(),
            LevelWall.LevelId => new LevelWall(),
            LevelRoll.LevelId => new LevelRoll(),
            LevelLoop.LevelId => new LevelLoop(),
            LevelCeiling.LevelId => new LevelCeiling(),
            LevelHole.LevelId => new LevelHole(),
            LevelSlot.LevelId => new LevelSlot(),
            LevelCarPark.LevelId => new LevelCarPark(),
            LevelTraffic.LevelId => new LevelTraffic(),
            LevelCourse.LevelId => new LevelCourse(),
            ProvingGround.LevelId => new ProvingGround(),
            _ => throw new ArgumentException($"Unknown level '{id}'. Known: {string.Join(", ", Ids)}"),
        };

        // ---- building blocks shared by the small levels and the full course

        protected static Block Floor(Vector2 halfSize) =>
            new(Surface.Platform, new Vector3(0f, -0.5f, 0f), new Vector3(2f * halfSize.x, 1f, 2f * halfSize.y));

        protected static Vector2 Within(ref Random random, float x0, float x1, float z0, float z1) => new(random.NextFloat(x0, x1), random.NextFloat(z0, z1));

        /// <summary>A wall across z with one rectangular opening in it.</summary>
        protected static IEnumerable<Block> WallWithOpening(float x, float z, float width, float height, Vector2 middle, Vector2 opening)
        {
            const float thickness = 1f;
            float left = middle.x - opening.x / 2f, right = middle.x + opening.x / 2f, bottom = middle.y - opening.y / 2f, top = middle.y + opening.y / 2f;
            Block Piece(float x0, float x1, float y0, float y1) =>
                new(Surface.Wall, new Vector3((x0 + x1) / 2f, (y0 + y1) / 2f, z), new Vector3(x1 - x0, y1 - y0, thickness));
            yield return Piece(x - width / 2f, left, 0f, height);
            yield return Piece(right, x + width / 2f, 0f, height);
            yield return Piece(left, right, 0f, bottom);
            yield return Piece(left, right, top, height);
        }

        const float PillarHeight = 6f;

        /// <summary>Rows of pillars across z. Every other row is shifted by half a gap, so there is no straight way through.</summary>
        protected static IEnumerable<Block> Pillars(float x, float halfWidth, float firstZ, float rowSpacing, int rows, float gap)
        {
            const float thickness = PillarWidth, height = PillarHeight;
            float pitch = gap + thickness;
            for (int row = 0; row < rows; row++)
                for (float px = -Mathf.Floor(halfWidth / pitch) * pitch + (row % 2 == 0 ? 0f : pitch / 2f); px <= halfWidth; px += pitch)
                    yield return new Block(Surface.Pillar, new Vector3(x + px, height / 2f, firstZ + row * rowSpacing), new Vector3(thickness, height, thickness));
        }

        /// <summary>One gate just behind each row. A row counts as passed only below the tops of its pillars: flying over them is not weaving through.</summary>
        protected static IEnumerable<Goal> PastThePillars(float x, float halfWidth, float firstZ, float rowSpacing, int rows) => Enumerable.Range(0, rows)
            .Select(row => Goal.Gate(new Vector3(x, PillarHeight / 2f, firstZ + row * rowSpacing + BehindPillars), 0f, new Vector2(2f * halfWidth, PillarHeight), Vector3.up));

        const float PillarWidth = 1.2f;
        public const float BehindPillars = 1f;      // m from the middle of a row to its gate

        /// <summary>The middle of the gap in a row of pillars that is nearest to x, measured from the middle of the row.</summary>
        public static float NearestGap(float x, int row, float gap)
        {
            float pitch = gap + PillarWidth, first = row % 2 == 0 ? pitch / 2f : 0f;
            return first + pitch * Mathf.Round((x - first) / pitch);
        }

        protected static Block RampUp(float x, float z, float width, float length, float degrees)
        {
            Quaternion tilt = Quaternion.Euler(-degrees, 0f, 0f);
            const float thickness = 0.4f;
            Vector3 foot = new(x, 0f, z);    // the front edge lies on the floor
            return new Block(Surface.Ramp, foot + tilt * new Vector3(0f, -thickness / 2f, length / 2f), new Vector3(width, thickness, length), tilt);
        }

        /// <summary>The wheels on the ramp, near its upper end.</summary>
        protected static Goal RampEnd(float x, float z, float length, float degrees)
        {
            Quaternion tilt = Quaternion.Euler(-degrees, 0f, 0f);
            return new Goal(new Vector3(x, 0f, z) + tilt * new Vector3(0f, 0f, length - 1.7f), tilt * Vector3.up, GoalKind.Touch);
        }

        public const float LoopRadius = 7.5f, LoopWidth = 4.6f, LoopShift = 6.2f;

        /// <summary>
        /// A loop driven towards +z. It winds sideways like a corkscrew, so that the way out lies beside the way in:
        /// in at x, out at x + LoopShift.
        /// </summary>
        public static IEnumerable<Block> LoopInPieces(float x, float z)
        {
            const int pieces = 60;
            const float thickness = LoopTrack.Thickness;
            for (int i = 0; i < pieces; i++)
            {
                (Vector3 a, _) = OnLoop(x, z, i / (float)pieces);
                (Vector3 b, _) = OnLoop(x, z, (i + 1) / (float)pieces);
                (_, Vector3 inward) = OnLoop(x, z, (i + 0.5f) / pieces);
                Quaternion turn = Quaternion.LookRotation(b - a, inward);
                yield return new Block(Surface.Ramp, (a + b) / 2f - turn * Vector3.up * (thickness / 2f), new Vector3(LoopWidth, thickness, (b - a).magnitude * 1.02f), turn);
            }
        }

        /// <summary>A point on the middle of the loop's track, and the direction towards its centre. Share runs from 0 to 1.</summary>
        public static (Vector3 point, Vector3 inward) OnLoop(float x, float z, float share)
        {
            float a = 2f * Mathf.PI * share;
            var inward = new Vector3(0f, Mathf.Cos(a), -Mathf.Sin(a));
            return (new Vector3(x + LoopShift * share, LoopRadius, z) - inward * LoopRadius, inward);
        }

        /// <summary>Whether a car is on its way round a loop, from the lowest point of the way in to a few metres behind the way out.</summary>
        public static bool IsRound(Vector2 loop, Vector3 car)
        {
            float x = car.x - loop.x, z = car.z - loop.y;
            bool inside = x > -LoopWidth / 2f && x < LoopShift + LoopWidth / 2f && Mathf.Abs(z) < LoopRadius && car.y < 2f * LoopRadius;
            return inside && (z > 0f || x > LoopWidth / 2f || car.y > LoopRadius);      // before the lowest point only on the way down
        }

        /// <summary>The way along the track at that point, level with it.</summary>
        public static Vector3 AlongLoop(float share)
        {
            float a = 2f * Mathf.PI * share;
            return new Vector3(LoopShift / (2f * Mathf.PI), LoopRadius * Mathf.Sin(a), LoopRadius * Mathf.Cos(a)).normalized;
        }

        /// <summary>Inside a loop the wheels stand on the parts that curve up, which lifts the car that much off the track below its middle.</summary>
        public const float LiftOnLoop = CarSpec.Wheelbase * CarSpec.Wheelbase / (8f * LoopRadius);     // m

        /// <summary>
        /// At every eighth of the way round but the ends. With a check at every quarter a car could fly from one to the next; between these it is less than
        /// 2 m from where one still counts to where the next one does.
        /// </summary>
        public static readonly float[] LoopChecks = { 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f };

        /// <summary>Three wheels on the track at each of the checks, one after the other: who has done them all has driven round the loop.</summary>
        protected static IEnumerable<Goal> RoundTheLoop(float x, float z) => LoopChecks.Select(share => OnLoop(x, z, share)).Select(at => new Goal(at.point, at.inward, GoalKind.Touch));

        public const float BayWidth = 2.9f, BayLength = 5.4f;

        /// <summary>
        /// A row of parked cars along x, centred on it, full or with one free bay. The cars on both sides of that one can stand further apart by some
        /// metres each; those that then have no room on the row any more are gone.
        /// </summary>
        protected static IEnumerable<Vehicle> ParkedRow(float x, float z, int bays, int? free = null, float apart = 0f)
        {
            for (int i = 0; i < bays; i++)
            {
                if (i == free) continue;
                Vector3 at = BayCentre(x, z, bays, i) + (free is { } gap ? (i < gap ? -apart : apart) : 0f) * Vector3.right;
                if (Mathf.Abs(at.x - x) + CarSpec.HalfWidth <= bays * BayWidth / 2f) yield return new Vehicle(VehicleKind.ParkedCar, at, i % 3 == 1 ? 180f : 0f);
            }
        }

        protected static IEnumerable<Rect> BayLines(float x, float z, int bays)
        {
            const float wide = 0.1f;
            for (int i = 0; i <= bays; i++) yield return new Rect(x + (i - bays / 2f) * BayWidth - wide / 2f, z - BayLength / 2f, wide, BayLength);
        }

        protected static Goal FreeBay(float x, float z, int bays, int bay) => Goal.Bay(BayCentre(x, z, bays, bay), 0f, new Vector2(BayWidth, BayLength));

        protected static Vector3 BayCentre(float x, float z, int bays, int bay) => new(x + (bay - (bays - 1) / 2f) * BayWidth, 0f, z);
    }
}
