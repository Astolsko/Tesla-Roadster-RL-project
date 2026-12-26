using System;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// A person driving through the brain's own eight actions, at the brain's own decision rate.
    /// Four raw thrusters are close to impossible to balance by hand, so flight assist (on by default) turns
    /// the arrow keys into rotation speeds and levels the car when they are released.
    /// </summary>
    public sealed class KeyboardDriver : IDriver
    {
        public bool Assist = true;
        public bool HoverHold;

        /// <summary>Tests replace this to press keys.</summary>
        public Func<KeyCode, bool> Pressed = Input.GetKey;

        const float PitchRate = 2f, RollRate = 7f;   // rad/s while an arrow key is held

        public void Decide(in CarState s, float[] a)
        {
            Act.Idle(a);
            a[Act.Throttle] = Axis(KeyCode.S, KeyCode.W);
            a[Act.Steer] = Axis(KeyCode.A, KeyCode.D);
            a[Act.Main] = Pressed(KeyCode.LeftShift) ? 1f : 0f;

            float nose = Axis(KeyCode.DownArrow, KeyCode.UpArrow);     // up arrow dips the nose
            float roll = Axis(KeyCode.RightArrow, KeyCode.LeftArrow);  // left arrow rolls left
            bool climb = Pressed(KeyCode.Space);
            bool flying = s.WheelsTouching < CarSpec.MinWheelsForSuction;
            float yaw = flying ? a[Act.Steer] : 0f;                    // A and D turn the car in the air as well
            float lift = climb ? 1f : 0f;

            if (!Assist)
            {
                a[Act.Yaw] = yaw;
                if (climb || nose != 0f || roll != 0f)
                    FlightControl.Corners(a, lift, roll * FlightControl.MaxRoll, nose * FlightControl.MaxPitch);
                return;
            }

            if (flying && HoverHold && !climb && s.Up.y > 0.3f)
                lift = (CarSpec.Gravity - 2.5f * s.Velocity.y) / (CarSpec.LiftToWeight * CarSpec.Gravity * s.Up.y);
            if (!flying && !climb) return;   // wheels down: leave the thrusters alone

            // Level towards whichever way up is nearer, so the car can also be flown wheels-up at a ceiling.
            Vector3 level = Vector3.zero;
            if (Mathf.Abs(s.Up.y) > 0.5f)
                level = 25f * s.ToLocal(Vector3.Cross(s.Up, s.Up.y > 0f ? Vector3.up : Vector3.down));
            float pitchAccel = nose != 0f ? 10f * (nose * PitchRate - s.AngularVelocity.x) : level.x - 8f * s.AngularVelocity.x;
            float rollAccel = roll != 0f ? 10f * (roll * RollRate - s.AngularVelocity.z) : level.z - 8f * s.AngularVelocity.z;
            FlightControl.Corners(a, lift, rollAccel, pitchAccel);
            a[Act.Yaw] = yaw != 0f ? yaw : Mathf.Clamp(-s.AngularVelocity.y, -1f, 1f);
        }

        float Axis(KeyCode negative, KeyCode positive) => (Pressed(positive) ? 1f : 0f) - (Pressed(negative) ? 1f : 0f);
    }
}
