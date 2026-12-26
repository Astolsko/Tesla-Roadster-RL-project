using System;
using System.Linq;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>What goes into and comes out of the brain. A change here would make every trained brain unusable.</summary>
    public sealed class InterfaceTests
    {
        [Test]
        public void ObservationBlocksFill89ValuesWithoutGaps()
        {
            (int start, int size)[] blocks =
            {
                (Observations.Position, 3), (Observations.Velocity, 3), (Observations.Forward, 3), (Observations.Up, 3),
                (Observations.AngularVelocity, 3), (Observations.WheelContact, 1), (Observations.Steering, 1),
                (Observations.Suspension, 4), (Observations.WheelSpin, 4), (Observations.GoalOffset, 3),
                (Observations.GoalNormal, 3), (Observations.ObstacleOffset, 3), (Observations.ObstacleVelocity, 3),
                (Observations.Rays, 2 * SensorRays.Count), (Observations.Edges, 4),
            };
            int next = 0;
            foreach ((int start, int size) in blocks)
            {
                Assert.AreEqual(next, start);
                next += size;
            }
            Assert.AreEqual(89, next);
            Assert.AreEqual(89, Observations.Size);
        }

        [Test]
        public void ActionOrderIsFixed()
        {
            int[] order = { Act.Throttle, Act.Steer, Act.FrontLeft, Act.FrontRight, Act.RearLeft, Act.RearRight, Act.Main, Act.Yaw };
            CollectionAssert.AreEqual(Enumerable.Range(0, 8), order);
            Assert.AreEqual(8, Act.Count);
        }

        [Test]
        public void ActionsMapToEffort()
        {
            CarCommand low = CarCommand.FromActions(new float[] { -1, -1, -1, -1, -1, -1, -1, -1 });
            CarCommand none = CarCommand.FromActions(new float[8]);
            CarCommand some = CarCommand.FromActions(Enumerable.Repeat(0.25f, 8).ToArray());
            CarCommand high = CarCommand.FromActions(new float[] { 1, 1, 1, 1, 1, 1, 1, 1 });
            Assert.AreEqual((-1f, -1f, -1f), (low.Throttle, low.Steer, low.Yaw));
            Assert.AreEqual(default(CarCommand), none, "an undecided brain does nothing");
            Assert.AreEqual((0.25f, 0.25f, 0.25f), (some.Throttle, some.Steer, some.Yaw));
            Assert.AreEqual((1f, 1f, 1f), (high.Throttle, high.Steer, high.Yaw));
            for (int i = 0; i < 4; i++)
                Assert.AreEqual((0f, 0.25f, 1f), (low.Corner(i), some.Corner(i), high.Corner(i)));
            Assert.AreEqual((0f, 0.25f, 1f), (low.Main, some.Main, high.Main));
        }

        [Test]
        public void EachCornerHasItsOwnAction()
        {
            for (int i = 0; i < 4; i++)
            {
                var actions = new float[Act.Count];
                Act.Idle(actions);
                actions[Act.FrontLeft + i] = 1f;
                CarCommand command = CarCommand.FromActions(actions);
                for (int j = 0; j < 4; j++) Assert.AreEqual(i == j ? 1f : 0f, command.Corner(j));
            }
        }

        [Test]
        public void BadActionsAreMadeSafe()
        {
            CarCommand wild = CarCommand.FromActions(new[] { 50f, -50f, 9f, -9f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.NaN });
            Assert.AreEqual((1f, -1f, 0f), (wild.Throttle, wild.Steer, wild.Yaw));
            Assert.AreEqual((1f, 0f, 0f, 1f), (wild.FrontLeft, wild.FrontRight, wild.RearLeft, wild.RearRight));
            Assert.AreEqual(0f, wild.Main);
        }

        [Test]
        public void IdleMeansNoEffortAtAll()
        {
            var actions = new float[Act.Count];
            Act.Idle(actions);
            Assert.AreEqual(default(CarCommand), CarCommand.FromActions(actions));
        }

        [Test]
        public void RaysAre24UnitVectorsThatMirrorLeftAndRight()
        {
            Assert.AreEqual(24, SensorRays.Directions.Length);
            foreach (Vector3 ray in SensorRays.Directions)
            {
                Assert.AreEqual(1f, ray.magnitude, 1e-5f);
                Vector3 mirrored = new(-ray.x, ray.y, ray.z);
                Assert.IsTrue(SensorRays.Directions.Any(r => Vector3.Distance(r, mirrored) < 1e-4f), $"{ray} has no mirror image");
            }
        }

        [Test]
        public void RaysLeaveNoBlindSpot()
        {
            var random = new System.Random(1);
            float worst = 0f;
            for (int i = 0; i < 20000; i++)
            {
                double z = 2 * random.NextDouble() - 1, a = 2 * Math.PI * random.NextDouble(), r = Math.Sqrt(1 - z * z);
                Vector3 direction = new((float)(r * Math.Cos(a)), (float)(r * Math.Sin(a)), (float)z);
                worst = Mathf.Max(worst, SensorRays.Directions.Min(ray => Vector3.Angle(ray, direction)));
            }
            TestContext.WriteLine($"MEASURED widest gap: {worst:0.0} degrees from the nearest ray");
            Assert.Less(worst, 42f);
        }

        [Test]
        public void SquashKeepsDirectionAndStaysBelowOne()
        {
            foreach (float length in new[] { 0f, 0.5f, 10f, 80f, 1e6f })
            {
                Vector3 offset = new Vector3(1f, -2f, 3f).normalized * length, squashed = Observations.Squash(offset);
                Assert.LessOrEqual(squashed.magnitude, 1f);
                Assert.AreEqual(length / (10f + length), squashed.magnitude, 1e-4f);
                if (length > 0f) Assert.Less(Vector3.Angle(offset, squashed), 0.1f);
            }
        }
    }
}
