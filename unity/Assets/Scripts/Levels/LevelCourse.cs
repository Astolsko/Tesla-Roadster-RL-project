using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL
{
    /// <summary>
    /// The full course: every obstacle of the small levels but the traffic once, in three lanes side by side. See docs/course.md.
    ///
    ///   lane A, away from the start:  zigzag, ramp, loop
    ///   lane B, back:                 wall, ceiling
    ///   lane C, away again:           hole, slot, car park
    ///
    /// The goals must be reached in order, so flying straight to the end is worth nothing. The whole course fits inside
    /// the 100 m square that the brain's position input covers.
    /// </summary>
    public sealed class LevelCourse : Level
    {
        public const string LevelId = "Course";
        const float LaneA = -32f, LaneB = 0f, LaneC = 32f, LaneHalfWidth = 15.5f;
        public const float LoopX = LaneA - 3f, LoopZ = 19f, FirstPillars = -29f, PillarsApart = 9f, PillarGap = 3.8f, RampZ = -5f, WallHeight = 3.5f;
        public const int PillarRows = 3;
        const float RampLength = 6f, RampDegrees = 10f, WallZ = 27f, CeilingZ = -4f, MarkerZ = -14f, HoleZ = -22f, SlotZ = -1f;
        static readonly Vector2 CeilingSize = new(26f, 40f);
        const int Bays = 9, Free = 5, FreeRow = 1;
        static readonly float[] Rows = { 19f, 25f, 35f };
        static readonly Vector2 Hole = new(3.8f, 2.6f), Slot = new(1.7f, 5f);
        const float HoleY = 5f, SlotY = 7f;

        public override string Id => LevelId;
        public override string Title => "Full course";
        public override string Task => "Zigzag, ramp, loop, wall, ceiling, hole, slot, and park in the free bay";
        public override float TimeLimit => 90f;
        public override Vector2 PlatformHalfSize => new(48f, 46f);

        /// <summary>The obstacle that each goal belongs to, in order.</summary>
        public static readonly string[] Stages = Enumerable.Repeat("Zigzag", PillarRows).Append("Ramp").Concat(Enumerable.Repeat("Loop", LoopChecks.Length))
            .Concat(new[] { "Wall", "Ceiling", "Hole", "Slot", "Parked" }).ToArray();

        /// <summary>Each obstacle once, with the last of its goals: whoever has reached that one is past it.</summary>
        public static readonly (string name, int goal)[] Obstacles = Stages.Select((name, goal) => (name, goal)).GroupBy(s => s.name).Select(g => g.Last()).ToArray();

        /// <summary>
        /// The small arena around an obstacle: its middle and its direction, so that the obstacle stands in it where it stands on the level that teaches it. The
        /// ceiling is shorter than on the level of that name; it begins at the same place.
        /// </summary>
        public static Place PlaceOf(string stage) => stage switch
        {
            "Zigzag" => new Place(new Vector3(LaneA, 0f, FirstPillars - LevelZigzag.FirstRow), 0f),
            "Ramp" or "Loop" => new Place(new Vector3(LoopX - LevelLoop.LoopX, 0f, LoopZ - LevelLoop.LoopZ), 0f),
            "Wall" => new Place(new Vector3(LaneB, 0f, WallZ), 180f),
            "Ceiling" => new Place(new Vector3(LaneB, 0f, CeilingZ + CeilingSize.y / 2f - LevelCeiling.HalfSize.y), 180f),
            "Hole" => new Place(new Vector3(LaneC, 0f, HoleZ), 0f),
            "Slot" => new Place(new Vector3(LaneC, 0f, SlotZ), 0f),
            _ => new Place(new Vector3(LaneC, 0f, Rows[FreeRow] - LevelCarPark.Rows[LevelCarPark.FreeRow]), 0f),
        };

        static readonly Place[] Places = Array.ConvertAll(Stages, PlaceOf);
        public override Place MeasuredFrom(int goal) => Places[goal];

        // Every obstacle is worth the same, however many goals it has. The last one is done with the drive.
        static readonly float[] Shares = Array.ConvertAll(Stages, stage => 1f / Obstacles.Length / Stages.Count(s => s == stage));
        static readonly int[] Done = Obstacles.Select(o => o.goal).Where(goal => goal < Stages.Length - 1).ToArray();
        public override float ShareOf(int goal, int goals) => Shares[goal];
        public override IReadOnlyList<int> Checkpoints => Done;
        public override IReadOnlyList<(string name, int goal)> Parts => Obstacles;

        // Nearer than on other levels, because the platform is so large. The corner that is cut off is empty.
        public override (Vector3 at, float yaw, float pitch, float distance)? Overview => (new Vector3(6f, 0f, -4f), -56f, 40f, 82f);

        /// <summary>The ceiling along x and z, in its small arena.</summary>
        public static readonly Rect CeilingSeenFromThere = new(-CeilingSize.x / 2f, -LevelCeiling.HalfSize.y, CeilingSize.x, CeilingSize.y);

        public override Block[] Blocks(float difficulty)
        {
            var blocks = new List<Block> { Floor(PlatformHalfSize) };
            // Low dividers, open at the ends where the lanes turn into each other
            blocks.Add(new Block(Surface.Wall, new Vector3((LaneA + LaneB) / 2f, 0.5f, -8f), new Vector3(0.4f, 1f, 74f)));
            blocks.Add(new Block(Surface.Wall, new Vector3((LaneB + LaneC) / 2f, 0.5f, 8f), new Vector3(0.4f, 1f, 74f)));

            blocks.AddRange(Pillars(LaneA, LaneHalfWidth - 0.7f, FirstPillars, PillarsApart, PillarRows, PillarGap));
            blocks.Add(RampUp(LoopX, RampZ, 6f, RampLength, RampDegrees));

            blocks.Add(new Block(Surface.Wall, new Vector3(LaneB, WallHeight / 2f, WallZ), new Vector3(2f * LaneHalfWidth, WallHeight, 1f)));
            blocks.Add(new Block(Surface.Ceiling, new Vector3(LaneB, LevelCeiling.Height + 0.5f, CeilingZ), new Vector3(CeilingSize.x, 1f, CeilingSize.y)));

            blocks.AddRange(WallWithOpening(LaneC, HoleZ, 2f * LaneHalfWidth, LevelHole.WallHeight, new Vector2(LaneC, HoleY), Hole));
            blocks.AddRange(WallWithOpening(LaneC, SlotZ, 2f * LaneHalfWidth, LevelHole.WallHeight, new Vector2(LaneC, SlotY), Slot));
            return blocks.ToArray();
        }

        public override Vector2[] Loops => new[] { new Vector2(LoopX, LoopZ) };

        public override Vehicle[] Vehicles(float difficulty) =>
            Rows.SelectMany((z, row) => ParkedRow(LaneC, z, Bays, row == FreeRow ? Free : null)).ToArray();

        public override IEnumerable<Rect> PaintedLines => Rows.SelectMany(z => BayLines(LaneC, z, Bays));

        public override EpisodeSetup Sample(ref Random random, float difficulty)
        {
            Vector2 start = Within(ref random, LaneA - 8f, LaneA + 8f, -43f, -37f);
            float heading = random.NextFloat(-10f, 10f);
            var goals = new List<Goal>(PastThePillars(LaneA, LaneHalfWidth, FirstPillars, PillarsApart, PillarRows)) { RampEnd(LoopX, RampZ, RampLength, RampDegrees) };
            goals.AddRange(RoundTheLoop(LoopX, LoopZ));
            goals.Add(Goal.Gate(new Vector3(LaneB, WallHeight + 3f, WallZ), 180f, new Vector2(2f * LaneHalfWidth, 6f), Vector3.up));
            goals.Add(LevelCeiling.Marker(LaneB, MarkerZ));
            goals.Add(Goal.Gate(new Vector3(LaneC, HoleY, HoleZ), 0f, Hole, Vector3.up));
            goals.Add(Goal.Gate(new Vector3(LaneC, SlotY, SlotZ), 0f, Slot, Vector3.right));
            goals.Add(FreeBay(LaneC, Rows[FreeRow], Bays, Free));
            return EpisodeSetup.OnFloor(start, heading, goals.ToArray());
        }

        public override bool HasPractice => true;

        /// <summary>From some moment of a drive that solved the course: at any of the obstacles, or on the way from one to the next.</summary>
        public override EpisodeSetup Practise(ref Random random, in EpisodeSetup whole, float difficulty)
        {
            EpisodeSetup setup = CourseFlights.Nudged(ref random, CourseFlights.Any(ref random));
            (setup.Goals, setup.WholeWay) = (whole.Goals, whole.WholeWayTo(setup.Reached));
            return setup;
        }
    }
}
