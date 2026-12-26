using System;
using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>What the car can and cannot do, measured in the physics engine.</summary>
    public sealed class CarPhysicsTests : PhysicsRig
    {
        /// <summary>A long road for speed tests, with the proving ground's ceiling over its start.</summary>
        sealed class Runway : Level
        {
            public const float CeilingHeight = 12f;
            public override string Id => "Runway";
            public override string Title => "";
            public override string Task => "";
            public override float TimeLimit => 600f;
            public override Vector2 PlatformHalfSize => new(100f, 600f);
            public override Block[] Blocks(float difficulty) => new[]
            {
                Floor(PlatformHalfSize),
                new Block(Surface.Ceiling, new Vector3(0f, CeilingHeight + 0.5f, 0f), new Vector3(60f, 1f, 60f)),
            };
            public override EpisodeSetup Sample(ref Unity.Mathematics.Random random, float difficulty) => throw new NotSupportedException();
        }

        protected override Level Level => new Runway();

        static readonly Quaternion UpsideDown = Quaternion.Euler(0f, 0f, 180f);
        static readonly Vector3 HighUp = new(200f, 30f, 0f);   // clear of the ceiling
        const float OnCeiling = Runway.CeilingHeight - CarSpec.RestHeight;

        static CarCommand Lift(float share) => new() { FrontLeft = share, FrontRight = share, RearLeft = share, RearRight = share };

        // ---- standing

        [Test]
        public void ParksLevelAndStill()
        {
            RocketCar car = AddCar(new Vector3(0f, CarSpec.RestHeight + 0.3f, 0f));
            Simulate(4f);
            CarState s = car.State;
            Assert.AreEqual(4, s.WheelsTouching);
            Assert.AreEqual(CarSpec.RestHeight, s.Position.y, 0.005f);
            Assert.Less(new Vector2(s.Position.x, s.Position.z).magnitude, 0.005f);
            Assert.Less(s.Velocity.magnitude, 0.001f);
            Assert.Greater(s.Up.y, 0.99999f);
            Assert.IsFalse(car.BodyTouched);
        }

        [Test]
        public void SurvivesADropOntoItsWheelsWithoutTheBodyTouching()
        {
            RocketCar car = AddCar(new Vector3(0f, CarSpec.RestHeight + 1.2f, 0f));
            Simulate(3f);
            Assert.IsFalse(car.BodyTouched);
            Assert.AreEqual(4, car.WheelsTouching);
        }

        [Test]
        public void LandingOnTheRoofIsMeasuredAsAnImpact()
        {
            RocketCar car = AddCar(new Vector3(100f, 2f + CarSpec.Roof, 0f), UpsideDown);   // the roof is 2 m above the floor
            Simulate(1.5f);
            Assert.IsTrue(car.BodyTouched);
            Assert.AreEqual(Mathf.Sqrt(2f * CarSpec.Gravity * 2f), car.HardestImpact, 0.4f);
            Assert.Greater(car.HardestImpact, CarSpec.CrashSpeed);
        }

        [Test]
        public void SpinningIntoTheGroundCountsAtThePointOfImpact()
        {
            RocketCar car = AddCar(new Vector3(100f, 1.6f, 0f));
            car.Body.angularVelocity = Vector3.forward * 6f;   // the falling side moves at about 6 m/s, the centre hardly
            Simulate(0.4f);
            Assert.IsTrue(car.BodyTouched);
            Assert.Greater(car.HardestImpact, 4f);
        }

        // ---- lift

        [Test]
        public void FourCornersLiftWith1Point8TimesTheWeight()
        {
            RocketCar car = AddCar(HighUp);
            car.Command = Lift(1f);
            Simulate(0.5f);
            // 0.8 g upwards, less a little drag
            Assert.AreEqual(0.8f * CarSpec.Gravity * 0.5f, car.Body.linearVelocity.y, 0.08f);
            Assert.Less(car.Body.angularVelocity.magnitude, 1e-3f);
        }

        [Test]
        public void TakesOffOnlyWithMoreThrustThanWeight([Values(0.5f, 0.6f)] float thrust)
        {
            RocketCar car = AddParkedCar(80f);
            car.Command = Lift(thrust);
            Simulate(3f);
            bool airborne = car.WheelsTouching == 0 && car.Body.position.y > 1f;
            Assert.AreEqual(thrust * CarSpec.LiftToWeight > 1f, airborne);
        }

        [Test]
        public void EachCornerTiltsTheCarAwayFromItself()
        {
            for (int i = 0; i < 4; i++)
            {
                RocketCar car = AddCar(HighUp + Vector3.right * 10f * i);
                var command = new CarCommand();
                if (i == 0) command.FrontLeft = 1f;
                if (i == 1) command.FrontRight = 1f;
                if (i == 2) command.RearLeft = 1f;
                if (i == 3) command.RearRight = 1f;
                car.Command = command;
            }
            Simulate(0.15f);
            for (int i = 0; i < 4; i++)
            {
                CarState s = Fleet.Cars[i].State;
                Assert.AreEqual(CarSpec.Corners[i].x < 0f, s.Right.y < 0f, $"corner {i}: its own side must rise");
                Assert.AreEqual(CarSpec.Corners[i].z > 0f, s.Forward.y > 0f, $"corner {i}: its own end must rise");
            }
        }

        // ---- suction

        [Test]
        public void HangsFromACeilingWithEverythingOff()
        {
            RocketCar car = AddCar(new Vector3(0f, OnCeiling, 0f), UpsideDown);
            Simulate(10f);
            Assert.AreEqual(4, car.WheelsTouching);
            Assert.AreEqual(OnCeiling, car.Body.position.y, 0.01f);
            Assert.Less(car.State.Up.y, -0.999f);
        }

        [Test]
        public void LetsGoOfACeilingOnlyWithMoreThrustThanWeight([Values(0.5f, 0.6f)] float thrust)
        {
            RocketCar car = AddCar(new Vector3(0f, OnCeiling, 0f), UpsideDown);
            float ramp = 0f;   // applied over a second: a sudden kick would bounce it off its springs
            Simulate(3f, () => car.Command = Lift(ramp = Mathf.Min(thrust, ramp + thrust * Dt)));
            Assert.AreEqual(thrust * CarSpec.LiftToWeight > 1f, car.Body.position.y < OnCeiling - 1f);
        }

        [Test]
        public void ThereIsNoSuctionInTheAir([Values(0f, 90f, 180f)] float roll)
        {
            RocketCar car = AddCar(HighUp, Quaternion.Euler(0f, 0f, roll));
            Simulate(0.5f);
            Assert.AreEqual(-CarSpec.Gravity * 0.5f, car.Body.linearVelocity.y, 0.05f);
            Assert.Less(new Vector2(car.Body.linearVelocity.x, car.Body.linearVelocity.z).magnitude, 1e-3f);
        }

        // ---- driving

        [Test]
        public void DrivesSteersAndStops()
        {
            RocketCar car = AddParkedCar(80f, -500f);
            car.Command.Throttle = 1f;
            float time = 0f, to15 = 0f;
            Simulate(30f, () =>
            {
                time += Dt;
                if (to15 == 0f && car.Body.linearVelocity.z >= 15f) to15 = time;
            });
            float top = car.Body.linearVelocity.z, start = car.Body.position.z;
            car.Command.Throttle = -1f;
            float stoppedAt = 0f;
            Simulate(6f, () => { if (stoppedAt == 0f && car.Body.linearVelocity.z < 0.5f) stoppedAt = car.Body.position.z; });
            TestContext.WriteLine($"MEASURED wheels only: 0 to 15 m/s in {to15:0.0} s, top speed {top:0.0} m/s, stops from there in {stoppedAt - start:0} m");
            Assert.That(to15, Is.InRange(2f, 8f));
            Assert.That(top, Is.InRange(15f, 17f));
            Assert.That(stoppedAt - start, Is.InRange(8f, 20f));
            Assert.IsFalse(car.BodyTouched);
        }

        [Test]
        public void PositiveSteeringTurnsRightWithoutTippingOver([Values(-1f, 1f)] float steer)
        {
            RocketCar car = AddParkedCar(0f, -300f);
            car.Command = new CarCommand { Throttle = 1f };
            Simulate(4f);
            car.Command.Steer = steer;
            float leastWheels = 4f;
            Simulate(2f, () => leastWheels = Mathf.Min(leastWheels, car.WheelsTouching));
            Assert.AreEqual(steer, Mathf.Sign(car.Body.position.x));
            Assert.Greater(Mathf.Abs(car.Body.position.x), 5f);
            Assert.GreaterOrEqual(leastWheels, 2f);
            Assert.IsFalse(car.BodyTouched);
        }

        [Test]
        public void ReversesWhenAlreadyStopped()
        {
            RocketCar car = AddParkedCar(80f);
            car.Command.Throttle = -1f;
            Simulate(4f);
            Assert.That(car.Body.linearVelocity.z, Is.InRange(-CarSpec.TopReverseSpeed, -3f));
        }

        [Test]
        public void YawThrusterWorksOnlyInTheAir()
        {
            RocketCar parked = AddParkedCar(80f), flying = AddCar(HighUp);
            parked.Command.Yaw = flying.Command.Yaw = 1f;
            Simulate(0.6f);
            Assert.Less(Vector3.Angle(parked.State.Forward, Vector3.forward), 0.01f);
            Assert.Greater(flying.State.Forward.x, 0.3f, "positive yaw turns the nose right");
        }

        // ---- sharing an arena

        [Test]
        public void CarsPassThroughEachOther()
        {
            RocketCar left = AddParkedCar(80f), right = AddParkedCar(80.5f);   // overlapping from the start
            left.Command.Throttle = 1f;
            Simulate(2f);
            Assert.IsFalse(left.BodyTouched || right.BodyTouched);
            Assert.AreEqual(80.5f, right.Body.position.x, 0.005f);
            Assert.Greater(left.Body.position.z, 8f);
        }

        /// <summary>
        /// Exact, down to the last bit, until the body hits something. From then on the engine may solve the body's
        /// two boxes in either order, depending on what was created before, and the last digit can differ.
        /// </summary>
        [Test]
        public void SameActionsGiveTheSameFlightAloneOrInACrowd()
        {
            float compared = 0f;
            for (int seed = 0; seed < 10; seed++)
            {
                List<Vector3> alone = FlyRandomly(1, seed), crowded = FlyRandomly(40, seed);
                CollectionAssert.AreEqual(alone, crowded);
                compared += alone.Count * Dt;
            }
            Assert.Greater(compared, 15f, "too little free flight to mean anything");
        }

        List<Vector3> FlyRandomly(int cars, int seed)
        {
            Clear();
            Build();
            for (int i = 0; i < cars; i++) AddParkedCar(80f + i % 5, i);
            var random = new System.Random(seed);
            var path = new List<Vector3>();
            var actions = new float[Act.Count];
            int step = 0;
            Simulate(6f, () =>
            {
                RocketCar first = Fleet.Cars[0];
                if (!first.BodyTouched) path.Add(first.Body.position);
                if (step++ % 3 != 0) return;
                for (int i = 0; i < Act.Count; i++) actions[i] = (float)(2.4 * random.NextDouble() - 1.0);
                foreach (RocketCar car in Fleet.Cars) car.Command = CarCommand.FromActions(actions);
            });
            return path;
        }

        [Test]
        public void ResetForgetsEverything()
        {
            RocketCar car = AddCar(new Vector3(100f, 3f, 0f), UpsideDown);
            car.Command = Lift(1f);
            car.Command.Steer = 1f;
            Simulate(1.5f);
            car.ResetTo(new Vector3(80f, CarSpec.RestHeight, 20f), Quaternion.identity);
            Assert.AreEqual((0f, false, 0f, default(CarCommand)), (car.HardestImpact, car.BodyTouched, car.SteerAngle, car.Command));
            Assert.AreEqual(Vector3.zero, car.Body.linearVelocity);
            Assert.AreEqual(Vector3.zero, car.Body.angularVelocity);
            Assert.AreEqual(4, car.WheelsTouching);
            Simulate(1f);
            Assert.Less(Vector3.Distance(car.Body.position, new Vector3(80f, CarSpec.RestHeight, 20f)), 0.005f);
        }

        /// <summary>Whatever a car did before, a reset must put it on exactly the same path as a new car.</summary>
        [Test]
        public void ResetIsExactWhateverHappenedBefore()
        {
            for (int seed = 0; seed < 20; seed++)
            {
                var random = new System.Random(seed);
                float Next(float low, float high) => low + (high - low) * (float)random.NextDouble();
                var position = new Vector3(Next(80f, 95f), CarSpec.RestHeight, Next(-300f, 300f));
                Quaternion heading = Quaternion.Euler(0f, Next(0f, 360f), 0f);
                RocketCar used = AddCar(new Vector3(100f, 6f, 0f), UnityEngine.Random.rotationUniform), fresh = AddCar(HighUp);
                used.Body.angularVelocity = new Vector3(Next(-8f, 8f), Next(-8f, 8f), Next(-8f, 8f));
                Simulate(2f);
                foreach (RocketCar car in new[] { used, fresh })
                {
                    car.ResetTo(position, heading);
                    car.Command = new CarCommand { Throttle = 1f, Steer = 0.3f, FrontLeft = 0.75f, FrontRight = 0.72f, RearLeft = 0.7f, RearRight = 0.71f };
                }
                Simulate(1.5f);
                Assert.AreEqual(fresh.Body.position, used.Body.position, $"seed {seed}");
                Assert.IsTrue(fresh.Body.position == used.Body.position && fresh.Body.position.x.Equals(used.Body.position.x) && fresh.Body.position.z.Equals(used.Body.position.z), $"seed {seed}: last digits differ");
            }
        }

        [Test]
        public void GravityMatchesTheSpec() => Assert.AreEqual(Vector3.down * CarSpec.Gravity, Physics.gravity);
    }
}
