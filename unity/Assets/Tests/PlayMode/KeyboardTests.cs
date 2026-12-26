using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>Can a person drive it? Keys are pressed by the test; everything after them is the real thing.</summary>
    public sealed class KeyboardTests : PhysicsRig
    {
        protected override Level Level => new ProvingGround();

        readonly HashSet<KeyCode> held = new();
        KeyboardDriver keyboard;
        RocketCar car;

        [SetUp]
        public void SitDown()
        {
            held.Clear();
            keyboard = new KeyboardDriver { Pressed = held.Contains };
            car = AddParkedCar(0f, 0f);
        }

        void Hold(float seconds, params KeyCode[] keys)
        {
            held.Clear();
            held.UnionWith(keys);
            var actions = new float[Act.Count];
            int step = 0;
            Simulate(seconds, () =>
            {
                if (step++ % 3 != 0) return;
                keyboard.Decide(car.State, actions);
                car.Command = CarCommand.FromActions(actions);
            });
        }

        [Test]
        public void DrivesAndSteers()
        {
            Hold(1.5f, KeyCode.W);
            Assert.Greater(car.Body.linearVelocity.z, 5f);
            Hold(0.8f, KeyCode.W, KeyCode.D);
            Assert.Greater(car.Body.linearVelocity.x, 1f, "D turns right");
            Hold(3f, KeyCode.S);
            Assert.Less(Vector3.Dot(car.Body.linearVelocity, car.State.Forward), 0f, "S brakes, then reverses");
            Assert.IsFalse(car.BodyTouched);
        }

        [Test]
        public void HoldsItsHeightWithF()
        {
            keyboard.HoverHold = true;
            Hold(1.2f, KeyCode.Space);
            Hold(3f);
            float height = car.Body.position.y;
            Assert.Greater(height, 3f);
            Hold(4f);
            Assert.AreEqual(height, car.Body.position.y, 0.2f);
            Assert.Greater(car.State.Up.y, 0.999f);
        }

        [Test]
        public void ArrowsTiltTheWayTheyPoint()
        {
            keyboard.HoverHold = true;
            Hold(1.2f, KeyCode.Space);
            Hold(0.25f, KeyCode.LeftArrow);
            Assert.Greater(car.State.Right.y, 0.1f, "left arrow drops the left side");
            Hold(1.5f);
            Assert.Greater(car.State.Up.y, 0.99f, "it levels itself when the key is released");
            Hold(0.3f, KeyCode.UpArrow);
            Assert.Less(car.State.Forward.y, -0.1f, "up arrow dips the nose");
            Hold(1.5f);
            Hold(0.5f, KeyCode.D);
            Assert.Greater(car.State.Forward.x, 0.1f, "D turns right in the air too");
        }

        [Test]
        public void ShiftPushesForwards()
        {
            Hold(1f, KeyCode.LeftShift);
            Assert.Greater(car.Body.linearVelocity.z, 5f);
        }

        [Test]
        public void WithoutAssistTheKeysAreRaw()
        {
            keyboard.Assist = false;
            var actions = new float[Act.Count];
            held.Add(KeyCode.Space);
            keyboard.Decide(car.State, actions);
            for (int i = Act.FrontLeft; i <= Act.RearRight; i++) Assert.AreEqual(1f, actions[i]);
            held.Clear();
            keyboard.Decide(car.State, actions);
            Assert.AreEqual(default(CarCommand), CarCommand.FromActions(actions));
        }

        /// <summary>The hardest thing on the proving ground, done with nothing but key presses. The timing is tight.</summary>
        [Test]
        public void APersonCanReachTheCeiling()
        {
            var caught = new List<string>();
            foreach (float climb in new[] { 1.14f, 1.2f, 1.26f })
                for (float roll = 0.3f; roll < 0.61f; roll += 0.03f)
                {
                    car.ResetTo(new Vector3(0f, CarSpec.RestHeight, 25f), Quaternion.identity);
                    Hold(climb, KeyCode.Space);
                    Hold(roll, KeyCode.Space, KeyCode.LeftArrow);
                    Hold(1.6f);
                    if (car.WheelsTouching >= 3 && car.State.Up.y < -0.95f && car.HardestImpact < CarSpec.CrashSpeed) caught.Add($"{climb:0.00}+{roll:0.00}");
                }
            TestContext.WriteLine($"MEASURED by keyboard, Space then Space + left arrow (s), the ceiling is caught with: {string.Join(", ", caught)}");
            Assert.GreaterOrEqual(caught.Count, 3);
        }
    }
}
