using Unity.Collections;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>A snapshot of the car's motion. Angular velocity is in the car's own frame: pitch, yaw, roll.</summary>
    public readonly struct CarState
    {
        public readonly Vector3 Position, Velocity, AngularVelocity, Up, Forward, Right;
        public readonly Quaternion Rotation;
        public readonly int WheelsTouching;
        public readonly bool BodyTouching;      // did the body, not a wheel, touch anything in the last physics step?

        public CarState(Vector3 position, Quaternion rotation, Vector3 velocity, Vector3 angularVelocityWorld, int wheelsTouching, bool bodyTouching = false)
        {
            Position = position;
            Rotation = rotation;
            Velocity = velocity;
            AngularVelocity = Quaternion.Inverse(rotation) * angularVelocityWorld;
            Up = rotation * Vector3.up;
            Forward = rotation * Vector3.forward;
            Right = rotation * Vector3.right;
            WheelsTouching = wheelsTouching;
            BodyTouching = bodyTouching;
        }

        CarState(in CarState same, Vector3 position)
        {
            this = same;
            Position = position;
        }

        CarState(in CarState same, in Place place)
        {
            this = same;
            Quaternion turn = Quaternion.Inverse(place.Turn);
            Position = place.Inside(same.Position);
            Rotation = turn * same.Rotation;
            Velocity = turn * same.Velocity;
            (Up, Forward, Right) = (turn * same.Up, turn * same.Forward, turn * same.Right);
        }

        /// <summary>The same car with its place measured from there, such as the middle of its arena.</summary>
        public CarState SeenFrom(Vector3 origin) => new(this, Position - origin);

        /// <summary>The same car as somebody sees it who stands there and looks that way.</summary>
        public CarState SeenFrom(in Place place) => new(this, place);

        public Vector3 ToLocal(Vector3 worldDirection) => Quaternion.Inverse(Rotation) * worldDirection;
    }

    public struct WheelContact
    {
        public bool Touching;
        public Vector3 Point, Normal;
        public float Compression;   // m; 0 when the tyre just touches
    }

    /// <summary>
    /// One rigidbody on four raycast wheels, with corner thrusters, a rear thruster and suction.
    /// It does not step itself: CarFleet senses all wheels in one batch, then applies forces to every car.
    /// </summary>
    [RequireComponent(typeof(Rigidbody))]
    public sealed class RocketCar : MonoBehaviour
    {
        public CarCommand Command;
        public readonly WheelContact[] Wheels = new WheelContact[4];
        public readonly float[] WheelSpeed = new float[4];   // m/s at the tread

        public Rigidbody Body { get; private set; }
        public int WheelsTouching { get; private set; }
        public float SteerAngle { get; private set; }        // degrees
        public bool BodyTouched { get; private set; }        // has the body, not a wheel, hit anything since the last reset?
        public float HardestImpact { get; private set; }     // m/s at the point where it hit

        Vector3 lastVelocity, lastSpin, lastCentre;          // just before the current physics step
        bool bodyTouching;

        public CarState State => new(Body.position, Body.rotation, Body.linearVelocity, Body.angularVelocity, WheelsTouching, bodyTouching);

        void Awake()
        {
            Body = GetComponent<Rigidbody>();
            Body.mass = CarSpec.Mass;
            Body.automaticCenterOfMass = false;
            Body.centerOfMass = CarSpec.CentreOfMass;
            Body.automaticInertiaTensor = false;
            Body.inertiaTensor = CarSpec.Inertia;
            Body.inertiaTensorRotation = Quaternion.identity;
            Body.linearDamping = 0f;                         // drag is quadratic, added in ApplyForces
            Body.angularDamping = CarSpec.AngularDamping;
            Body.maxAngularVelocity = CarSpec.MaxAngularSpeed;
            Body.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
            Body.sleepThreshold = 0f;
            bodyMaterial ??= new PhysicsMaterial("Car body") { dynamicFriction = 0.4f, staticFriction = 0.4f, bounciness = 0.1f };
            foreach (Collider part in GetComponentsInChildren<Collider>()) part.sharedMaterial = bodyMaterial;
        }

        static PhysicsMaterial bodyMaterial;

        /// <summary>A car with physics and nothing to look at. The prefab adds the visuals and the agent.</summary>
        public static GameObject BuildBody(string name = "Rocket car")
        {
            var car = new GameObject(name) { layer = Layers.Car };
            foreach (Bounds part in CarSpec.BodyBoxes)
            {
                var box = car.AddComponent<BoxCollider>();
                box.center = part.center;
                box.size = part.size;
            }
            car.AddComponent<Rigidbody>();
            car.AddComponent<RocketCar>();
            return car;
        }

        /// <summary>Stops the car dead where it is, until it is reset.</summary>
        public void Freeze()
        {
            Command = default;
            if (!Body.isKinematic) Body.linearVelocity = Body.angularVelocity = Vector3.zero;
            Body.isKinematic = true;
        }

        /// <summary>Puts the car somewhere, moving at this velocity (world axes) and turning at this rate (its own axes).</summary>
        public void ResetTo(Vector3 position, Quaternion rotation, Vector3 velocity = default, Vector3 spin = default)
        {
            Body.isKinematic = false;
            transform.SetPositionAndRotation(position, rotation);
            // Rotation first. The engine stores the centre of mass, so setting the rotation last would shift the position
            // by a rounding error left over from the previous episode, and the same seed would not repeat exactly.
            Body.rotation = rotation;
            Body.position = position;
            Body.linearVelocity = velocity;
            Body.angularVelocity = rotation * spin;
            Command = default;
            SteerAngle = 0f;
            HardestImpact = 0f;
            BodyTouched = bodyTouching = false;
            float roll = Vector3.Dot(velocity, rotation * Vector3.forward);
            for (int i = 0; i < 4; i++) WheelSpeed[i] = roll;
            SenseWheelsNow();
        }

        // ---- wheels

        public void WriteWheelRays(NativeArray<RaycastCommand> commands, int first)
        {
            Quaternion rotation = Body.rotation;
            Vector3 position = Body.position, up = rotation * Vector3.up;
            for (int i = 0; i < 4; i++)
                commands[first + i] = new RaycastCommand(
                    position + rotation * CarSpec.WheelMounts[i] + up * CarSpec.RayStart, -up, Layers.WorldOnly, CarSpec.RayLength);
        }

        public void ReadWheelHits(NativeArray<RaycastHit> hits, int first)
        {
            Vector3 up = Body.rotation * Vector3.up;
            WheelsTouching = 0;
            for (int i = 0; i < 4; i++) SetWheel(i, hits[first + i], up);
        }

        /// <summary>Senses this car's wheels outside the batch. Needed right after a reset.</summary>
        void SenseWheelsNow()
        {
            Quaternion rotation = Body.rotation;
            Vector3 up = rotation * Vector3.up;
            WheelsTouching = 0;
            for (int i = 0; i < 4; i++)
            {
                Vector3 origin = Body.position + rotation * CarSpec.WheelMounts[i] + up * CarSpec.RayStart;
                Physics.Raycast(origin, -up, out RaycastHit hit, CarSpec.RayLength, Layers.WorldMask, QueryTriggerInteraction.Ignore);
                SetWheel(i, hit, up);
            }
        }

        void SetWheel(int i, in RaycastHit hit, Vector3 up)
        {
            bool touching = hit.distance > 0f && Vector3.Dot(hit.normal, up) > CarSpec.MinWheelAlignment;
            Wheels[i] = new WheelContact
            {
                Touching = touching,
                Point = hit.point,
                Normal = hit.normal,
                Compression = touching ? CarSpec.RayLength - hit.distance : 0f,
            };
            if (touching) WheelsTouching++;
        }

        // ---- forces

        public void ApplyForces(float dt)
        {
            Quaternion rotation = Body.rotation;
            Vector3 position = Body.position;
            Vector3 up = rotation * Vector3.up, forward = rotation * Vector3.forward;
            Vector3 centre = position + rotation * CarSpec.CentreOfMass;
            Vector3 velocity = Body.linearVelocity, spin = Body.angularVelocity;
            (lastVelocity, lastSpin, lastCentre) = (velocity, spin, centre);
            bodyTouching = false;     // the physics step that follows will say

            Vector3 force = -CarSpec.AirDrag * velocity.magnitude * velocity;
            Vector3 torque = Vector3.zero;

            // Thrusters
            for (int i = 0; i < 4; i++)
            {
                Vector3 thrust = up * (CarSpec.CornerThrust * Command.Corner(i));
                force += thrust;
                torque += Vector3.Cross(position + rotation * CarSpec.Corners[i] - centre, thrust);
            }
            force += forward * (CarSpec.MainThrust * Command.Main);

            float forwardSpeed = Vector3.Dot(velocity, forward);
            float steerLimit = Mathf.Min(CarSpec.MaxSteer, Mathf.Rad2Deg * Mathf.Atan(
                CarSpec.Wheelbase * CarSpec.CorneringLimit / Mathf.Max(1f, forwardSpeed * forwardSpeed)));
            SteerAngle = Mathf.MoveTowards(SteerAngle, Command.Steer * steerLimit, CarSpec.SteerRate * dt);

            if (WheelsTouching == 0)
            {
                torque += up * (CarSpec.YawTorque * Command.Yaw);
                for (int i = 0; i < 4; i++)
                    WheelSpeed[i] = Mathf.MoveTowards(WheelSpeed[i], Command.Throttle * CarSpec.TopSpeed, 40f * dt);
            }
            else
            {
                if (WheelsTouching >= CarSpec.MinWheelsForSuction) force -= up * CarSpec.Suction(up.y);

                float drive = DriveForce(Command.Throttle, forwardSpeed)
                    - CarSpec.EngineBraking * (1f - Mathf.Abs(Command.Throttle)) * forwardSpeed;
                Quaternion steer = Quaternion.AngleAxis(SteerAngle, up);
                for (int i = 0; i < 4; i++)
                {
                    WheelContact wheel = Wheels[i];
                    if (!wheel.Touching) continue;

                    Vector3 arm = wheel.Point - centre;
                    Vector3 slip = velocity + Vector3.Cross(spin, arm);
                    float load = CarSpec.SpringRate * wheel.Compression
                        + CarSpec.BumpStopRate * Mathf.Max(0f, wheel.Compression - CarSpec.BumpStopStart)
                        - CarSpec.DamperRate * Vector3.Dot(slip, wheel.Normal);
                    load = Mathf.Clamp(load, 0f, CarSpec.MaxWheelLoad);

                    Vector3 heading = i < 2 ? steer * forward : forward;
                    Vector3 across = Vector3.Cross(wheel.Normal, heading).normalized;
                    Vector3 along = Vector3.Cross(across, wheel.Normal);
                    Vector3 tyre = along * (drive / 4f) - across * (CarSpec.LateralStiffness * Vector3.Dot(slip, across));
                    tyre = Vector3.ClampMagnitude(tyre, CarSpec.TyreGrip * load);   // friction circle

                    Vector3 total = wheel.Normal * load + tyre;
                    force += total;
                    torque += Vector3.Cross(arm, total);
                    WheelSpeed[i] = Vector3.Dot(slip, along);
                }
            }

            Body.AddForce(force);
            Body.AddTorque(torque);
        }

        /// <summary>Throttle against the direction of travel brakes first, then drives.</summary>
        static float DriveForce(float throttle, float speed)
        {
            if (throttle >= 0f)
                return speed < -0.5f
                    ? throttle * CarSpec.BrakeForce
                    : throttle * CarSpec.DriveForce * Mathf.Clamp01(1f - speed / CarSpec.TopSpeed);
            return speed > 0.5f
                ? throttle * CarSpec.BrakeForce
                : throttle * CarSpec.ReverseForce * Mathf.Clamp01(1f + speed / CarSpec.TopReverseSpeed);
        }

        void OnCollisionEnter(Collision collision) => FeelContact(collision);
        void OnCollisionStay(Collision collision) => FeelContact(collision);

        // Only the body has colliders, so this is always the body against the world. Speculative collision detection
        // also reports surfaces the car merely passes close to, at 15 m/s even the road 15 cm below it. Those carry
        // no impulse, and counting them would punish clean landings as crashes.
        void FeelContact(Collision collision)
        {
            if (collision.impulse.sqrMagnitude < 1e-6f) return;
            BodyTouched = bodyTouching = true;
            for (int i = 0; i < collision.contactCount; i++)
            {
                ContactPoint contact = collision.GetContact(i);
                Vector3 speed = lastVelocity + Vector3.Cross(lastSpin, contact.point - lastCentre);
                HardestImpact = Mathf.Max(HardestImpact, -Vector3.Dot(speed, contact.normal));
            }
        }
    }
}
