using System;
using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// The 24 distance rays of every car, cast in one batch. They are fixed to the car, cover the whole sphere
    /// (nothing is more than 42 degrees from a ray) and are denser straight ahead, because seeing the
    /// edges of a hole in a wall needs finer spacing than knowing that a wall is there. Left and right mirror.
    /// </summary>
    public sealed class SensorRays : IDisposable
    {
        public const int Count = 24;
        public const float Range = 30f;

        public static readonly Vector3[] Directions = MakeDirections();

        readonly List<RocketCar> cars = new();
        NativeArray<RaycastCommand> commands;
        NativeArray<RaycastHit> hits;
        float[] distances = Array.Empty<float>();   // m; Range when nothing was hit
        bool[] hit = Array.Empty<bool>();

        static Vector3[] MakeDirections()
        {
            var list = new List<Vector3>();
            void Add(float yaw, float elevation) => list.Add(Quaternion.Euler(-elevation, yaw, 0f) * Vector3.forward);
            foreach (float elevation in new[] { -18f, 0f, 18f })          // 9 ahead
                foreach (float yaw in new[] { -18f, 0f, 18f }) Add(yaw, elevation);
            foreach (float yaw in new[] { -50f, 50f, -90f, 90f, -135f, 135f, 180f }) Add(yaw, 0f);   // 7 around
            Add(0f, 90f); Add(0f, -90f);                                  // roof and floor
            Add(0f, 60f); Add(0f, -60f);                                  // up and down ahead
            foreach (float elevation in new[] { 50f, -50f })               // 4 over and under the rear corners
                foreach (float yaw in new[] { -120f, 120f }) Add(yaw, elevation);
            return list.ToArray();
        }

        public int Add(RocketCar car)
        {
            cars.Add(car);
            Dispose();
            commands = new NativeArray<RaycastCommand>(cars.Count * Count, Allocator.Persistent);
            hits = new NativeArray<RaycastHit>(cars.Count * Count, Allocator.Persistent);
            Array.Resize(ref distances, cars.Count * Count);
            Array.Resize(ref hit, cars.Count * Count);
            return cars.Count - 1;
        }

        public void CastAll()
        {
            for (int c = 0, k = 0; c < cars.Count; c++)
            {
                Vector3 origin = cars[c].Body.position;
                Quaternion rotation = cars[c].Body.rotation;
                for (int i = 0; i < Count; i++, k++)
                    commands[k] = new RaycastCommand(origin, rotation * Directions[i], Layers.WorldOnly, Range);
            }
            RaycastCommand.ScheduleBatch(commands, hits, 32).Complete();
            for (int k = 0; k < hits.Length; k++) Store(k, hits[k].distance);
        }

        /// <summary>Casts for one car outside the batch. Needed when it is reset between casting and observing.</summary>
        public void CastOne(int slot)
        {
            Vector3 origin = cars[slot].Body.position;
            Quaternion rotation = cars[slot].Body.rotation;
            for (int i = 0; i < Count; i++)
            {
                Physics.Raycast(origin, rotation * Directions[i], out RaycastHit result, Range, Layers.WorldMask, QueryTriggerInteraction.Ignore);
                Store(slot * Count + i, result.distance);
            }
        }

        void Store(int k, float distance)
        {
            hit[k] = distance > 0f;
            distances[k] = hit[k] ? distance : Range;
        }

        public float Distance(int slot, int ray) => distances[slot * Count + ray];
        public bool Hit(int slot, int ray) => hit[slot * Count + ray];

        public void Dispose()
        {
            if (commands.IsCreated) commands.Dispose();
            if (hits.IsCreated) hits.Dispose();
        }
    }
}
