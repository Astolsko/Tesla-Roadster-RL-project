using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Climbs behind the truck, flies over it in its own lane, where the bus never is, and lands on the road ahead. Proves that the level can be solved, and
    /// before the truck comes by.
    /// </summary>
    public sealed class TrafficPilot : IDriver
    {
        const float Over = 1.6f;            // m between the truck's roof and the car's origin
        const float Clear = 3f;             // m that the car's middle keeps from the truck's nose and tail while it is lower than that
        const float Fast = 14f;             // m/s

        readonly Arena arena;
        readonly Episode episode;

        public TrafficPilot(Arena arena, Episode episode)
        {
            this.arena = arena;
            this.episode = episode;
        }

        public void Decide(in CarState s, float[] a)
        {
            Vector3 p = s.Position - arena.Origin, truck = arena.VehicleAt(LevelTraffic.Truck) - arena.Origin;
            float over = LevelTraffic.Roof + Over;
            if (episode.Stage > 0 && p.z > truck.z + LevelTraffic.Nose + Clear)
            {
                WallPilot.Land(a, s, episode.Goal.CarTarget, over, Fast);
                return;
            }
            float room = truck.z + LevelTraffic.Tail - Clear - p.z;                  // m left behind the truck
            float speed = p.y < over - 0.6f && room > -1f ? Mathf.Clamp(4f + 1.5f * room, 0f, Fast) : Fast;     // 4 m/s is as fast as the truck
            Vector3 accel = new(3f * (LevelTraffic.Lane - p.x) - 3.2f * s.Velocity.x, Mathf.Clamp(5f * (over - p.y) - 4f * s.Velocity.y, -6f, 7f), Mathf.Clamp(2f * (speed - s.Velocity.z), -6f, 9f));
            FlightControl.Fly(a, s, accel, Vector3.forward, 25f);
        }
    }
}
