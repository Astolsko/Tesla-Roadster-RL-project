using System;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// The 89 numbers the brain sees. Size, order and scales are identical on every level: change any of them
    /// and no trained brain can be loaded again. Slots a level does not use stay at zero. All values are in [-1, 1].
    /// </summary>
    public static class Observations
    {
        public const int Size = 89;

        // First index of each block
        public const int Position = 0;           // 3  arena axes; x and z / 50 m, height / 25 m. On the course: those of the obstacle that comes next, see Level.MeasuredFrom
        public const int Velocity = 3;           // 3  car frame; / 35 m/s
        public const int Forward = 6;            // 3  arena axes; unit vector
        public const int Up = 9;                 // 3  arena axes; unit vector
        public const int AngularVelocity = 12;   // 3  car frame; / 14 rad/s
        public const int WheelContact = 15;      // 1  wheels touching / 4
        public const int Steering = 16;          // 1  / 32 degrees
        public const int Suspension = 17;        // 4  0 hanging, 1 fully compressed
        public const int WheelSpin = 21;         // 4  tread speed / 35 m/s
        public const int GoalOffset = 25;        // 3  car frame; squashed, see Squash
        public const int GoalNormal = 28;        // 3  car frame; unit vector: where the roof should point next, see Episode.RoofTowards
        public const int ObstacleOffset = 31;    // 3  car frame; squashed
        public const int ObstacleVelocity = 34;  // 3  car frame, relative; / 35 m/s
        public const int Rays = 37;              // 48 distance / 30 m then hit flag, for each of 24 rays
        public const int Edges = 85;             // 4  ahead, right, behind, left; / 50 m

        /// <summary>The blocks in words, for a person who looks at them.</summary>
        public static readonly (int first, int count, string name)[] Blocks =
        {
            (Position, 3, "place"), (Velocity, 3, "speed"), (Forward, 3, "nose"), (Up, 3, "roof"), (AngularVelocity, 3, "spin"), (WheelContact, 10, "wheels"), (GoalOffset, 3, "goal"),
            (GoalNormal, 3, "goal's up"), (ObstacleOffset, 6, "traffic"), (Rays, 48, "24 rays: distance, hit"), (Edges, 4, "edges"),
        };

        public const float HorizontalScale = 50f, HeightScale = 25f, SpeedScale = 35f, SquashDistance = 10f;

        /// <summary>
        /// Keeps the direction and maps any length to less than 1, with 10 m at one half. Parking needs sub-metre
        /// resolution near the goal, which dividing by the largest distance on any level would throw away.
        /// </summary>
        public static Vector3 Squash(Vector3 offset) => offset / (SquashDistance + offset.magnitude);

        // Velocity and spin are given in the car's frame because the goal and obstacle are too: the brain then
        // never has to learn to rotate one into the other. Forward and up still say how the car is oriented.
        public static void Write(Span<float> obs, RocketCar car, Arena arena, in Place place, in Goal goal, Vector3 roofTowards, SensorRays rays, int slot)
        {
            obs.Clear();
            CarState state = car.State, seen = state.SeenFrom(arena.Origin).SeenFrom(place);
            Vector3 p = seen.Position;
            Put(obs, Position, new Vector3(p.x / HorizontalScale, p.y / HeightScale, p.z / HorizontalScale));
            Put(obs, Velocity, state.ToLocal(state.Velocity) / SpeedScale);
            Put(obs, Forward, seen.Forward);
            Put(obs, Up, seen.Up);
            Put(obs, AngularVelocity, state.AngularVelocity / CarSpec.MaxAngularSpeed);
            obs[WheelContact] = state.WheelsTouching / 4f;
            obs[Steering] = car.SteerAngle / CarSpec.MaxSteer;
            for (int i = 0; i < 4; i++)
            {
                obs[Suspension + i] = car.Wheels[i].Compression / CarSpec.SuspensionTravel;
                obs[WheelSpin + i] = car.WheelSpeed[i] / SpeedScale;
            }
            Put(obs, GoalOffset, Squash(state.ToLocal(goal.TargetFrom(state.Position) - state.Position)));
            Put(obs, GoalNormal, state.ToLocal(roofTowards));
            if (arena.NearestTraffic(state.Position, out Vector3 obstacle, out Vector3 obstacleVelocity))
            {
                Put(obs, ObstacleOffset, Squash(state.ToLocal(obstacle - state.Position)));
                Put(obs, ObstacleVelocity, state.ToLocal(obstacleVelocity - state.Velocity) / SpeedScale);
            }
            for (int i = 0; i < SensorRays.Count; i++)
            {
                obs[Rays + 2 * i] = rays.Distance(slot, i) / SensorRays.Range;
                obs[Rays + 2 * i + 1] = rays.Hit(slot, i) ? 1f : 0f;
            }
            Span<float> edges = obs.Slice(Edges, 4);
            arena.EdgeDistances(state.Position, state.Forward, edges);
            for (int i = 0; i < 4; i++) edges[i] /= HorizontalScale;

            for (int i = 0; i < Size; i++) obs[i] = Mathf.Clamp(obs[i], -1f, 1f);
        }

        static void Put(Span<float> obs, int at, Vector3 v)
        {
            obs[at] = v.x;
            obs[at + 1] = v.y;
            obs[at + 2] = v.z;
        }
    }
}
