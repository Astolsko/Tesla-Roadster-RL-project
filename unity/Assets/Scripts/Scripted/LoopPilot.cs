using System.Linq;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Takes the ramp, drives round the loop and parks. Proves that the level can be solved. The loop winds sideways like a corkscrew: whoever enters it slightly
    /// turned to the right and then keeps straight on follows it, because the straightest way round a tube is a corkscrew.
    /// </summary>
    public sealed class LoopPilot : IDriver
    {
        const float LookAhead = 4f;                         // m
        const float OverTheRamp = 8f;                       // m/s
        public float IntoTheLoop = 10f, RoundTheLoop = 11f; // m/s
        public static readonly int UpToTheTop = Level.LoopChecks.Count(check => check <= 0.5f);

        readonly Arena arena;
        readonly Episode episode;
        GoalDriver.Way way;

        public LoopPilot(Arena arena, Episode episode)
        {
            this.arena = arena;
            this.episode = episode;
        }

        public void Decide(in CarState s, float[] a)
        {
            if (episode.Elapsed < 0.1f) way = default;
            Vector3 at = s.Position - arena.Origin;
            bool done = episode.Stage > Level.LoopChecks.Length;
            if (done && (s.Up.y > 0.95f && at.y < 1f))
            {
                float[] edges = new float[4];
                arena.EdgeDistances(s.Position, s.Forward, edges);
                GoalDriver.Drive(a, s, episode.Goal.CarTarget - s.Position, edges[0], edges[2], ref way);
                return;
            }
            Follow(a, s, at, LevelLoop.LoopX, LevelLoop.LoopZ, rampAhead: episode.Stage == 0, pastTheTop: episode.Stage > UpToTheTop, IntoTheLoop, RoundTheLoop);
        }

        /// <summary>Along the middle of the way to the loop and round it. Everything is in arena coordinates.</summary>
        public static void Follow(float[] a, in CarState s, Vector3 at, float x, float z, bool rampAhead, bool pastTheTop, float into, float round)
        {
            Act.Idle(a);
            if (s.WheelsTouching < 2)       // over the end of the ramp
            {
                Vector3 turn = FlightControl.TiltTowards(s, Vector3.up);
                FlightControl.Corners(a, (CarSpec.Gravity + FlightControl.Settle(s, 0f, 2f)) / (CarSpec.LiftToWeight * CarSpec.Gravity), turn.z, turn.x);
                a[Act.Yaw] = FlightControl.YawTowards(s, Vector3.forward);
                return;
            }
            bool onTheLoop = at.z > z || at.y > 1f && !rampAhead || pastTheTop;
            Vector3 target;
            if (onTheLoop)
            {
                float angle = Mathf.Atan2(at.z - z, Level.LoopRadius - at.y);       // 0 at the bottom, growing on the way up
                if (angle < 0f && pastTheTop) angle += 2f * Mathf.PI;
                float share = angle / (2f * Mathf.PI) + LookAhead / (2f * Mathf.PI * Level.LoopRadius);
                (Vector3 point, Vector3 inward) = Level.OnLoop(x, z, share);
                target = point + inward * CarSpec.RestHeight;
            }
            else
            {
                // Towards the way in, and there already turned a little to the right
                float ahead = at.z + LookAhead, slope = Level.AlongLoop(0f).x / Level.AlongLoop(0f).z;
                target = new Vector3(x + slope * (ahead > z ? ahead - z : -0.5f * Mathf.Clamp01((z - ahead) / 6f)), at.y, ahead);
            }
            Vector3 to = s.ToLocal(target - at);
            a[Act.Steer] = Mathf.Clamp(3f * to.x / new Vector2(to.x, to.z).magnitude, -1f, 1f);
            // The engine alone is too weak for the way up.
            a[Act.Main] = onTheLoop && !pastTheTop ? Mathf.Clamp01(0.5f * (round - Vector3.Dot(s.Velocity, s.Forward))) : 0f;
            a[Act.Throttle] = Mathf.Clamp(0.5f * ((rampAhead ? OverTheRamp : at.y > 2f ? round : into) - Vector3.Dot(s.Velocity, s.Forward)), -1f, 1f);
        }
    }
}
