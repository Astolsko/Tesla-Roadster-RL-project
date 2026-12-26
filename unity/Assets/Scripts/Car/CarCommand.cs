using System;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Index of each policy output. The order never changes: trained brains depend on it.</summary>
    public static class Act
    {
        /// <summary>
        /// Raise it, here and in python/rocketcar/paths.py, when the same answers of a brain start to do something else: brains
        /// trained before then no longer fit. 1: a rocket ran at half power at 0. 2: it is off at 0 and below.
        /// </summary>
        public const int Version = 2;

        public const int Throttle = 0, Steer = 1;
        public const int FrontLeft = 2, FrontRight = 3, RearLeft = 4, RearRight = 5;
        public const int Main = 6, Yaw = 7;
        public const int Count = 8;

        /// <summary>Hands off: no drive, no steering, every thruster off.</summary>
        public static void Idle(float[] a) => Array.Clear(a, 0, Count);
    }

    /// <summary>What the car is being told to do, in physical units of effort.</summary>
    public struct CarCommand
    {
        public float Throttle, Steer, Yaw;                          // -1 to 1
        public float FrontLeft, FrontRight, RearLeft, RearRight;    // 0 to 1
        public float Main;                                          // 0 to 1

        public readonly float Corner(int i) => i switch { 0 => FrontLeft, 1 => FrontRight, 2 => RearLeft, _ => RearRight };

        /// <summary>Maps eight values in [-1, 1] to a command. Out-of-range and NaN inputs are made safe.</summary>
        public static CarCommand FromActions(ReadOnlySpan<float> a) => new()
        {
            Throttle = Signed(a[Act.Throttle]),
            Steer = Signed(a[Act.Steer]),
            FrontLeft = Unit(a[Act.FrontLeft]),
            FrontRight = Unit(a[Act.FrontRight]),
            RearLeft = Unit(a[Act.RearLeft]),
            RearRight = Unit(a[Act.RearRight]),
            Main = Unit(a[Act.Main]),
            Yaw = Signed(a[Act.Yaw]),
        };

        static float Signed(float v) => float.IsNaN(v) ? 0f : Mathf.Clamp(v, -1f, 1f);

        /// <summary>
        /// A rocket fires only on a positive command. An undecided brain answers about 0 to everything and explores around that. With half
        /// power at 0 it nearly floats, and never once stands still for long enough to find out that parking pays.
        /// </summary>
        static float Unit(float v) => float.IsNaN(v) ? 0f : Mathf.Clamp01(v);
    }
}
