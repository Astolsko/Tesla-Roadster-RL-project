using System;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Drives the whole course in one go: the pilots of the single levels one after the other. Each of them sees its obstacle in a small arena of its own, as on
    /// the level that it was written for. This one brings the car from one obstacle to the next: it lines it up in front of the ramp, drives it from the
    /// loop round to the wall and lets it land where the next pilot can begin.
    /// </summary>
    public sealed class CoursePilot : IDriver
    {
        enum Part { Zigzag, Ramp, Loop, ToTheWall, Wall, Ceiling, Hole, Slot, Catch, Park }

        // Where the pilots bring the car after their own obstacle, on the ground of the course. There the next one takes over.
        static readonly Vector3 BeforeTheWall = new(-14f, 0f, 39f), BeforeTheCeiling = new(0f, 0f, 3f), BeforeTheHole = new(24f, 0f, -36f);
        const float Near = 3.5f, Fast = 9f;                 // m from such a place, m/s
        const float Hop = 1.3f, FootOfTheRamp = 2.6f;       // m above the floor and before the ramp where it lines up with it
        // There are only 21 m between the wall with the hole and the one with the slot, and then the parked cars come soon. So the run at the slot is short, it
        // begins higher up, and the car goes through as high as it fits.
        static readonly SlotPilot.Room BehindTheHole = new() { LineUpAt = -17.6f, Low = 3.2f, Through = 7.9f, RunsOnFrom = -14.5f };

        /// <summary>One obstacle as its pilot sees it. When its goals are reached, the pilot is shown a place to land.</summary>
        sealed class Leg : IDrive
        {
            readonly CoursePilot course;
            readonly int first, count;
            readonly Place place;
            readonly Goal after;

            public Leg(CoursePilot course, string obstacle, Vector3? after = null)
            {
                this.course = course;
                first = Array.IndexOf(LevelCourse.Stages, obstacle);
                count = Array.LastIndexOf(LevelCourse.Stages, obstacle) - first + 1;
                place = LevelCourse.PlaceOf(obstacle);
                this.after = new Goal(after ?? default, Vector3.up).SeenFrom(place);
            }

            public CarState See(in CarState world) => world.SeenFrom(course.arena.Origin).SeenFrom(place);
            public void Edges(in CarState seen, Span<float> into) => course.arena.EdgeDistances(place.Outside(seen.Position) + course.arena.Origin, place.Turn * seen.Forward, into);
            public float Elapsed => course.episode.Elapsed - course.since;
            public int Stage => Mathf.Clamp(course.episode.Stage - first, 0, count);
            public Goal Goal => Stage < count ? course.episode.Goal.Moved(-course.arena.Origin).SeenFrom(place) : after;
            public float Rolled => course.since == 0f ? course.episode.Given.Roll : 0f;
        }

        readonly Arena arena;
        readonly Episode episode;
        readonly Leg zigzag, ramp, loop, wall, ceiling, hole, slot, park;
        readonly CeilingPilot atTheCeiling;
        readonly HolePilot atTheHole;
        readonly SlotPilot atTheSlot;
        readonly BayPilot atThePark;
        readonly ZigzagPilot.Curve curve = new();
        GoalDriver.Way way;
        Part part;
        float since;            // when the pilot of this part took over
        bool linedUp;

        public CoursePilot(Arena arena, Episode episode)
        {
            this.arena = arena;
            this.episode = episode;
            zigzag = new Leg(this, "Zigzag");
            ramp = new Leg(this, "Ramp");
            loop = new Leg(this, "Loop");
            wall = new Leg(this, "Wall", BeforeTheCeiling);
            ceiling = new Leg(this, "Ceiling", BeforeTheHole);
            hole = new Leg(this, "Hole");
            slot = new Leg(this, "Slot");
            park = new Leg(this, "Parked");
            atTheCeiling = new CeilingPilot(ceiling, LevelCourse.CeilingSeenFromThere);
            atTheHole = new HolePilot(hole);
            atTheSlot = new SlotPilot(slot, BehindTheHole);
            atThePark = new BayPilot(park);
        }

        void Go(Part next)
        {
            part = next;
            since = episode.Elapsed;
            (way, linedUp) = (default, false);
            curve.Row = -1;
        }

        static float Level(Vector3 way) => new Vector2(way.x, way.z).magnitude;

        /// <summary>From a practice start it goes on where that start is on the way.</summary>
        Part Begin(in CarState world)
        {
            Vector3 atTheWall = wall.See(world).Position;
            return LevelCourse.Stages[episode.Stage] switch
            {
                "Zigzag" => Part.Zigzag,
                "Ramp" => Part.Ramp,
                "Loop" => Part.Loop,
                "Wall" => Mathf.Abs(atTheWall.x) < 16f && atTheWall.z < (atTheWall.y > 1f ? 0f : -5f) ? Part.Wall : atTheWall.y > 1f || world.Up.y < 0.9f ? Part.Loop : Part.ToTheWall,
                "Ceiling" => episode.Given.Roll == 0f && (atTheWall.z < 10f || Level(BeforeTheCeiling - world.Position + arena.Origin) > Near || world.Velocity.y < -0.5f) ? Part.Wall : Part.Ceiling,
                "Hole" => hole.See(world).Position.x < -14f ? Part.Ceiling : Part.Hole,
                "Slot" => HolePilot.IsThrough(hole.See(world)) ? Part.Slot : Part.Hole,
                _ => world.Up.y < 0.95f && slot.See(world).Position.z < 8f ? Part.Slot : slot.See(world).Position.z < 15f && (world.Velocity.y < -0.5f || world.Velocity.z > 4f) ? Part.Catch : Part.Park,
            };
        }

        public void Decide(in CarState world, float[] a)
        {
            if (episode.Elapsed < 0.05f)
            {
                Go(Begin(world));
                since = 0f;
            }
            string next = LevelCourse.Stages[Mathf.Min(episode.Stage, episode.Stages - 1)];
            Vector3 at = world.Position - arena.Origin;
            bool standing = world.WheelsTouching >= 3 && world.Up.y > 0.95f;
            if (part == Part.Zigzag && next != "Zigzag") Go(Part.Ramp);
            if (part == Part.Ramp && next == "Loop") Go(Part.Loop);
            if (part == Part.Loop && next == "Wall" && standing && at.y < 1f) Go(Part.ToTheWall);
            if (part == Part.ToTheWall && Level(BeforeTheWall - at) < Near) Go(Part.Wall);
            if (part == Part.Wall && next == "Ceiling" && standing && Level(BeforeTheCeiling - at) < Near && world.Velocity.magnitude < 0.5f) Go(Part.Ceiling);
            if (part == Part.Ceiling && atTheCeiling.IsDown && Level(BeforeTheHole - at) < Near) Go(Part.Hole);
            if (part == Part.Hole && next == "Slot" && HolePilot.IsThrough(hole.See(world))) Go(Part.Slot);
            if (part == Part.Slot && next == "Parked" && episode.Elapsed > since && atTheSlot.IsThrough) Go(Part.Catch);
            if (part == Part.Catch && world.Velocity.y > -0.5f && Mathf.Abs(world.Velocity.z) < 4f) Go(Part.Park);

            switch (part)
            {
                case Part.Zigzag:
                    CarState s = zigzag.See(world);
                    ZigzagPilot.Follow(a, s, s.Position, curve, zigzag.Stage, 0f, LevelZigzag.FirstRow, LevelCourse.PillarsApart, LevelCourse.PillarGap);
                    break;
                case Part.Ramp:
                    TakeTheRamp(a, ramp.See(world));
                    break;
                case Part.Loop:
                    s = loop.See(world);
                    LoopPilot.Follow(a, s, s.Position, LevelLoop.LoopX, LevelLoop.LoopZ, rampAhead: false, pastTheTop: loop.Stage > LoopPilot.UpToTheTop - 1, 10f, 11f);
                    break;
                case Part.ToTheWall:
                    s = wall.See(world);
                    Span<float> edges = stackalloc float[4];
                    wall.Edges(s, edges);
                    GoalDriver.Drive(a, s, LevelCourse.PlaceOf("Wall").Inside(BeforeTheWall) - s.Position, edges[0], edges[2], ref way, Fast);
                    break;
                case Part.Wall:
                    s = wall.See(world);
                    WallPilot.Decide(a, s, LevelCourse.PlaceOf("Wall").Inside(BeforeTheCeiling), new Barrier(0f, LevelCourse.WallHeight));
                    break;
                case Part.Ceiling:
                    atTheCeiling.Decide(world, a);
                    break;
                case Part.Hole:
                    atTheHole.Decide(world, a);
                    break;
                case Part.Slot:
                    atTheSlot.Decide(world, a);
                    break;
                case Part.Catch:
                    // Behind the slot it falls, with the parked cars ahead. Only a level car has all its lift, so it first catches its fall and then brakes.
                    s = slot.See(world);
                    if (standing) FlightControl.Park(a, s);
                    else FlightControl.Fly(a, s, s.Velocity.y < -2f ? Vector3.up * CarSpec.Gravity : new Vector3(-2f * s.Velocity.x, CarSpec.Gravity, -1.5f * s.Velocity.z), Vector3.forward, 20f);
                    break;
                default:
                    atThePark.Decide(world, a);
                    break;
            }
        }

        /// <summary>
        /// There are only five metres between the last pillars and the ramp. Whoever comes out of a gap beside it hops over in front of it: straight on until the
        /// tail is clear of the pillars, then sideways.
        /// </summary>
        void TakeTheRamp(float[] a, in CarState s)
        {
            float foot = LevelCourse.PlaceOf("Ramp").Inside(new Vector3(0f, 0f, LevelCourse.RampZ)).z;
            var off = new Vector3(LevelLoop.LoopX - s.Position.x, CarSpec.RestHeight + Hop - s.Position.y, foot - FootOfTheRamp - s.Position.z);
            float askew = Vector3.Angle(Vector3.ProjectOnPlane(s.Forward, Vector3.up), Vector3.forward);
            if (episode.Elapsed <= since + 1e-4f) linedUp = s.WheelsTouching >= 3 && Mathf.Abs(off.x) < 1f && askew < 20f;
            if (Mathf.Abs(off.x) < 0.3f && Mathf.Abs(off.z) < 0.5f && s.Velocity.magnitude < 0.5f && askew < 5f) linedUp = true;
            if (linedUp)
            {
                LoopPilot.Follow(a, s, s.Position, LevelLoop.LoopX, LevelLoop.LoopZ, rampAhead: true, pastTheTop: false, 10f, 11f);
                return;
            }
            float sideways = off.z < 0.8f ? Mathf.Clamp(2.5f * off.x - 3f * s.Velocity.x, -4f, 4f) : -3f * s.Velocity.x;
            var accel = new Vector3(sideways, Mathf.Clamp(6f * off.y - 5f * s.Velocity.y, -6f, 7f), Mathf.Clamp(2.5f * off.z - 3f * s.Velocity.z, -4f, 4f));
            FlightControl.Fly(a, s, accel, Vector3.forward, 15f);
        }
    }
}
