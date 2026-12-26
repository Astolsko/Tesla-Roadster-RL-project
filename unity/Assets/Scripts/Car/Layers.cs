using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Cars touch the world and nothing else, so any number of them can share one arena.</summary>
    public static class Layers
    {
        public const int World = 8, Car = 9;
        public const int WorldMask = 1 << World;

        public static readonly QueryParameters WorldOnly = new(WorldMask, false, QueryTriggerInteraction.Ignore, false);

        public static void ApplyCollisionMatrix()
        {
            for (int other = 0; other < 32; other++) Physics.IgnoreLayerCollision(Car, other, other != World);
        }
    }
}
