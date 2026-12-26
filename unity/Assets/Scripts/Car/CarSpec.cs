using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Every physical constant of the car, in SI units and degrees. The car, the scripted pilots, the
    /// observations and the tests all read from here, so they cannot disagree.
    /// Wheels and corner thrusters are always ordered front-left, front-right, rear-left, rear-right.
    /// </summary>
    public static class CarSpec
    {
        public const float Gravity = 9.81f;
        public const float Mass = 1200f;
        public const float Weight = Mass * Gravity;

        // ---- shape: a low two-seater, 4.1 m long and 1.1 m tall on its wheels. The boxes that collide follow the
        // bodywork drawn by CarBody: the floor between the axles, the raised nose and tail, the bonnet and the cabin.
        // The raised ends clear a 20 degree ramp and the start of a loop; a flat floor would strike both.
        public static readonly Bounds[] BodyBoxes =
        {
            new(new Vector3(0f, -0.06f, 0f), new Vector3(1.86f, 0.42f, 3f)),
            new(new Vector3(0f, 0.01f, 1.765f), new Vector3(1.8f, 0.28f, 0.53f)),
            new(new Vector3(0f, 0.01f, -1.765f), new Vector3(1.8f, 0.28f, 0.53f)),
            new(new Vector3(0f, 0.25f, -0.25f), new Vector3(1.6f, 0.2f, 3.3f)),
            new(new Vector3(0f, 0.52f, -0.3f), new Vector3(1.2f, 0.34f, 1.6f)),
        };
        public const float Roof = 0.69f, Underside = -0.27f;   // m above and below the car's origin
        public const float Middle = (Roof + Underside) / 2f, HalfHeight = (Roof - Underside) / 2f, HalfWidth = 0.93f, HalfLength = 2.03f;    // of the body, m
        public static readonly Vector3 CentreOfMass = new(0f, -0.15f, 0f);

        // Pitch, yaw and roll inertia of a solid 1.9 x 1.1 x 4.1 m box with this mass.
        public static readonly Vector3 Inertia = new(
            Mass / 12f * (1.1f * 1.1f + 4.1f * 4.1f),
            Mass / 12f * (1.9f * 1.9f + 4.1f * 4.1f),
            Mass / 12f * (1.9f * 1.9f + 1.1f * 1.1f));

        // ---- thrusters. There is none on the roof: a ceiling can only be reached with momentum from take-off.
        public const float LiftToWeight = 1.8f;
        public const float CornerThrust = LiftToWeight * Weight / 4f;
        // At the very corners. A planar study put the lowest ceiling the car can reach wheels-up at 8.7 m with
        // a 0.9 m lever and 10.7 m with 0.7 m.
        public const float CornerX = 0.9f, CornerZ = 1.8f;
        public static readonly Vector3[] Corners =
        {
            new(-CornerX, -0.1f, CornerZ), new(CornerX, -0.1f, CornerZ),
            new(-CornerX, -0.1f, -CornerZ), new(CornerX, -0.1f, -CornerZ),
        };
        public const float MainThrust = 12000f;     // through the centre of mass: 1.02 g forward
        public const float YawTorque = 6000f;       // airborne only

        // ---- air
        public const float AirDrag = 13f;           // N per (m/s)^2: about 30 m/s flat out in any direction
        public const float AngularDamping = 1f;     // 1/s
        public const float MaxAngularSpeed = 14f;   // rad/s

        // ---- wheels and suspension
        // Parked, the body is 15 cm off the ground. Dropped flat from 1.2 m it uses 6 cm of that.
        public const float WheelRadius = 0.3f;
        public const float SuspensionTravel = 0.2f;
        const float WheelX = 0.77f, WheelY = 0.04f, WheelZ = 1.25f;
        public static readonly Vector3[] WheelMounts =   // wheel centre when fully compressed
        {
            new(-WheelX, WheelY, WheelZ), new(WheelX, WheelY, WheelZ),
            new(-WheelX, WheelY, -WheelZ), new(WheelX, WheelY, -WheelZ),
        };
        public const float SpringRate = 70000f;     // N/m per wheel: 4 cm of sag at rest
        public const float DamperRate = 7000f;      // N s/m per wheel: about 0.8 of critical
        public const float BumpStopStart = 0.12f;   // m of compression where the stiffer stop begins
        public const float BumpStopRate = 250000f;  // N/m per wheel, on top of the spring
        public const float MaxWheelLoad = 60000f;
        public const float RayStart = 0.15f;        // wheel rays start this far above the mount, inside the body
        public const float RayLength = RayStart + SuspensionTravel + WheelRadius;
        public const float MinWheelAlignment = 0.35f; // a surface steeper than this to the car does not carry the wheel

        /// <summary>Height of the car's origin above a flat floor when parked.</summary>
        public const float RestHeight = SuspensionTravel - Weight / (4f * SpringRate) + WheelRadius - WheelY;

        // ---- tyres and drive
        public const float TyreGrip = 1.3f;
        public const float LateralStiffness = 5000f;  // N s/m per wheel
        public const float DriveForce = 9000f, ReverseForce = 6000f, BrakeForce = 14000f;
        // Speeds at which the wheels stop pushing. Air drag keeps the car to about 16 m/s on wheels alone.
        public const float TopSpeed = 25f, TopReverseSpeed = 8f;
        public const float EngineBraking = 600f;      // N s/m with the throttle at zero, fading out at full throttle
        public const float MaxSteer = 32f, SteerRate = 200f;   // degrees, degrees per second
        public const float CorneringLimit = 14f;      // m/s^2: steering narrows with speed to what the tyres can hold
        public const float Wheelbase = 2f * WheelZ;

        // ---- damage
        public const float CrashSpeed = 3f;           // m/s: a body impact at least this hard counts as a crash

        /// <summary>
        /// Suction that presses the car onto the surface its wheels are touching. It tops up gravity so that
        /// the total is always exactly the car's weight: nothing on the floor, twice the weight on a ceiling.
        /// A constant suction cannot work: holding the car upside down needs more than its weight, and that
        /// much on the floor would beat the 1.8x thrusters and pin the car down for good.
        /// </summary>
        public static float Suction(float upY) => Weight * (1f - upY);

        public const int MinWheelsForSuction = 2;
    }
}
