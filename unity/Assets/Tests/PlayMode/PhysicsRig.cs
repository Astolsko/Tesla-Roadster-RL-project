using System;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>One arena and its cars, stepped by hand so tests run as fast as the CPU allows.</summary>
    public abstract class PhysicsRig
    {
        protected const float Dt = 0.02f;
        protected Arena Arena;
        protected CarFleet Fleet;

        protected abstract Level Level { get; }

        [SetUp]
        public void Build()
        {
            Physics.simulationMode = SimulationMode.Script;
            Layers.ApplyCollisionMatrix();
            Arena = new Arena(Level);
            Fleet = new CarFleet();
        }

        [TearDown]
        public void Clear()
        {
            foreach (RocketCar car in Fleet.Cars) UnityEngine.Object.DestroyImmediate(car.gameObject);
            Fleet.Dispose();
            Arena.Destroy();
            Physics.simulationMode = SimulationMode.FixedUpdate;
        }

        protected RocketCar AddCar(Vector3 position, Quaternion? rotation = null)
        {
            var car = RocketCar.BuildBody().GetComponent<RocketCar>();
            Fleet.Add(car);
            car.ResetTo(position, rotation ?? Quaternion.identity);
            return car;
        }

        protected RocketCar AddParkedCar(float x = 0f, float z = 5f) => AddCar(new Vector3(x, CarSpec.RestHeight, z));

        protected void Simulate(float seconds, Action everyStep = null)
        {
            for (int i = 0; i < Mathf.RoundToInt(seconds / Dt); i++)
            {
                Fleet.SenseWheels();
                everyStep?.Invoke();
                Fleet.ApplyForces(Dt);
                Physics.Simulate(Dt);
            }
            Fleet.SenseWheels();
        }
    }
}
