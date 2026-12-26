using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Jumps the wall across the platform and parks behind it. Proves that the level can be solved within its time limit, and flies the
    /// manoeuvre "wall" on the practice ground.
    /// </summary>
    public sealed class WallPilot : IDriver
    {
        const float Clearance = 1.4f;      // m between the top of the wall and the car's centre
        const float Fast = 9f;             // m/s

        readonly Arena arena;
        readonly Episode episode;

        public WallPilot(Arena arena, Episode episode)
        {
            this.arena = arena;
            this.episode = episode;
        }

        public void Decide(in CarState s, float[] a)
        {
            Barrier wall = arena.Barrier.Value;
            Decide(a, s.SeenFrom(arena.Origin), episode.Goal.CarTarget - arena.Origin, wall);
        }

        /// <summary>Everything is in arena coordinates, and the car comes from the side where z is smaller. Returns what it is doing.</summary>
        public static string Decide(float[] a, in CarState s, Vector3 goal, in Barrier wall)
        {
            Vector3 toGoal = goal - s.Position;
            toGoal.y = 0f;
            float toWall = wall.Z - s.Position.z, clear = wall.Height + Clearance;
            bool past = toWall < -3f;

            if (past)
            {
                Land(a, s, goal, clear);
                return s.WheelsTouching >= 3 ? "parking" : "landing";
            }
            if (s.WheelsTouching >= 2 && toWall > 15f)
            {
                Act.Idle(a);
                a[Act.Throttle] = 1f;
                a[Act.Steer] = Mathf.Clamp(3f * s.ToLocal(toGoal.normalized).x, -1f, 1f);
                return "driving at the wall";
            }

            // Wait for height near the wall.
            Fly(a, s, toGoal, clear, s.Position.y < clear - 0.5f ? Mathf.Clamp((toWall - 4f) * 1.2f, 0f, Fast) : Fast);
            return "climbing over";
        }

        /// <summary>
        /// Comes down a slope that ends well above the goal, stops there, then settles straight down and parks: the car sits so low that
        /// landing while still leaning back to brake would scrape its tail.
        /// </summary>
        public static void Land(float[] a, in CarState s, Vector3 goal, float highest, float fastest = Fast)
        {
            Vector3 toGoal = goal - s.Position;
            toGoal.y = 0f;
            bool stopped = new Vector2(s.Velocity.x, s.Velocity.z).magnitude < 1.5f;
            if (s.WheelsTouching >= 3) FlightControl.Park(a, s, Vector3.Dot(toGoal, s.Forward));
            else Fly(a, s, toGoal, Mathf.Min(highest, CarSpec.RestHeight + 1f + 0.6f * toGoal.magnitude), fastest, toGoal.magnitude < 1.5f && stopped);
        }

        /// <summary>Towards the goal at a speed that can still be stopped by leaning back.</summary>
        static void Fly(float[] a, in CarState s, Vector3 toGoal, float height, float fastest, bool settle = false)
        {
            Vector3 level = new(s.Velocity.x, 0f, s.Velocity.z);
            float speed = Mathf.Min(fastest, Mathf.Sqrt(2f * 3f * toGoal.magnitude));
            Vector3 accel = toGoal.magnitude < 3f ? 1.5f * toGoal - 2.5f * level : 2f * (toGoal.normalized * speed - level);
            accel.y = settle ? FlightControl.Settle(s, 0f, 5f) : Mathf.Clamp(5f * (height - s.Position.y) - 4f * s.Velocity.y, -6f, 7f);
            Vector3 heading = toGoal.magnitude > 4f ? toGoal.normalized : Vector3.ProjectOnPlane(s.Forward, Vector3.up).normalized;
            FlightControl.Fly(a, s, accel, heading, 25f);
        }
    }
}
