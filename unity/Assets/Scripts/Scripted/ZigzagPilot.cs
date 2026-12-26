using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Weaves through the rows of pillars on a smooth curve that passes the middle of a gap in each, then parks. Proves that the level can be solved.</summary>
    public sealed class ZigzagPilot : IDriver
    {
        const float LookAhead = 3.5f, Speed = 7f;       // m, m/s

        readonly Arena arena;
        readonly Episode episode;
        readonly Curve curve = new();
        GoalDriver.Way way;

        /// <summary>Where it comes from and where it goes, from one gap to the next.</summary>
        public sealed class Curve
        {
            public Vector2 From, To;        // x and z
            public int Row = -1;            // the row that To lies in
        }

        public ZigzagPilot(Arena arena, Episode episode)
        {
            this.arena = arena;
            this.episode = episode;
        }

        public void Decide(in CarState s, float[] a)
        {
            if (episode.Elapsed < 0.05f) (way, curve.Row) = (default, -1);
            if (episode.Stage >= LevelZigzag.Rows)
            {
                float[] edges = new float[4];
                arena.EdgeDistances(s.Position, s.Forward, edges);
                GoalDriver.Drive(a, s, episode.Goal.CarTarget - s.Position, edges[0], edges[2], ref way);
                return;
            }
            Follow(a, s, s.Position - arena.Origin, curve, episode.Stage, 0f, LevelZigzag.FirstRow, LevelZigzag.Apart, LevelZigzag.Gap(arena.Difficulty));
        }

        /// <summary>Everything is in arena coordinates; x is the middle of the rows.</summary>
        public static void Follow(float[] a, in CarState s, Vector3 at, Curve curve, int row, float x, float firstRow, float apart, float gap)
        {
            Act.Idle(a);
            if (row != curve.Row)
            {
                curve.From = curve.Row >= 0 ? curve.To : new Vector2(at.x, at.z);
                curve.To = new Vector2(x + Level.NearestGap(at.x - x, row, gap), firstRow + row * apart);
                curve.Row = row;
            }
            float ahead = at.z + LookAhead, share = Mathf.InverseLerp(curve.From.y, curve.To.y, ahead);
            Vector3 to = s.ToLocal(new Vector3(Mathf.SmoothStep(curve.From.x, curve.To.x, share) - at.x, 0f, LookAhead));
            a[Act.Steer] = to.z < 0f ? Mathf.Sign(to.x) : Mathf.Clamp(3f * to.x / new Vector2(to.x, to.z).magnitude, -1f, 1f);
            a[Act.Throttle] = Mathf.Clamp(0.5f * ((Mathf.Abs(to.x) > to.z ? 4f : Speed) - Vector3.Dot(s.Velocity, s.Forward)), -1f, 1f);
        }
    }
}
