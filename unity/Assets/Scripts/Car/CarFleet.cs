using System;
using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Senses the wheels of every car in one batched raycast and applies all forces.</summary>
    public sealed class CarFleet : IDisposable
    {
        readonly List<RocketCar> cars = new();
        NativeArray<RaycastCommand> rays;
        NativeArray<RaycastHit> hits;

        public IReadOnlyList<RocketCar> Cars => cars;

        public void Add(RocketCar car)
        {
            cars.Add(car);
            Dispose();
            rays = new NativeArray<RaycastCommand>(cars.Count * 4, Allocator.Persistent);
            hits = new NativeArray<RaycastHit>(cars.Count * 4, Allocator.Persistent);
        }

        public void SenseWheels()
        {
            for (int i = 0; i < cars.Count; i++) cars[i].WriteWheelRays(rays, i * 4);
            RaycastCommand.ScheduleBatch(rays, hits, 32).Complete();
            for (int i = 0; i < cars.Count; i++) cars[i].ReadWheelHits(hits, i * 4);
        }

        public void ApplyForces(float dt)
        {
            for (int i = 0; i < cars.Count; i++) cars[i].ApplyForces(dt);
        }

        public void Dispose()
        {
            if (rays.IsCreated) rays.Dispose();
            if (hits.IsCreated) hits.Dispose();
        }
    }
}
