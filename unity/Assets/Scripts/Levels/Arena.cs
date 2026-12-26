using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>The built geometry of one level, shared by every car in it.</summary>
    public sealed class Arena
    {
        public readonly Level Level;
        public readonly Vector3 Origin;
        public Barrier? Barrier { get; private set; }
        public float Difficulty { get; private set; }
        readonly MaterialSet materials;    // null without graphics
        readonly List<(Vehicle vehicle, Rigidbody body)> traffic = new();
        GameObject root;
        Block[] blocks = Array.Empty<Block>();
        Vehicle[] vehicles = Array.Empty<Vehicle>();
        float trafficTime;

        public Arena(Level level, Vector3 origin = default, MaterialSet materials = null, float difficulty = 1f)
        {
            Level = level;
            Origin = origin;
            this.materials = materials;
            SetDifficulty(difficulty);
        }

        /// <summary>Puts up the obstacles for a difficulty. Does nothing if they are the same as before.</summary>
        public void SetDifficulty(float difficulty)
        {
            Difficulty = difficulty;
            Block[] newBlocks = Level.Blocks(difficulty);
            Vehicle[] newVehicles = Level.Vehicles(difficulty);
            if (root != null && newBlocks.SequenceEqual(blocks) && newVehicles.SequenceEqual(vehicles)) return;
            Destroy();
            (blocks, vehicles, Barrier) = (newBlocks, newVehicles, Level.WallAcross(difficulty));
            root = new GameObject($"Arena {Level.Id}");
            root.transform.position = Origin;
            foreach (Block block in blocks) Build(block);
            foreach (Vector2 loop in Level.Loops) BuildLoop(loop);
            for (int i = 0; i < vehicles.Length; i++) Build(vehicles[i], i);
            if (materials != null) foreach (Rect line in Level.PaintedLines) materials.Paint(root.transform, line);
            Physics.SyncTransforms();
        }

        void Build(in Block block)
        {
            GameObject box = materials == null ? new GameObject() : GameObject.CreatePrimitive(PrimitiveType.Cube);
            box.name = block.Surface.ToString();
            box.layer = Layers.World;
            box.transform.SetParent(root.transform, false);
            box.transform.SetLocalPositionAndRotation(block.Centre, block.Rotation);
            box.transform.localScale = block.Size;
            if (materials == null) box.AddComponent<BoxCollider>();
            else materials.Dress(box.GetComponent<Renderer>(), block);
        }

        void BuildLoop(Vector2 at)
        {
            var track = new GameObject("Loop") { layer = Layers.World };
            track.transform.SetParent(root.transform, false);
            track.transform.localPosition = new Vector3(at.x, 0f, at.y);
            var surface = track.AddComponent<MeshCollider>();
            surface.sharedMesh = LoopTrack.Surface;
            surface.excludeLayers = 1 << Layers.Car;
            track.AddComponent<MeshCollider>().sharedMesh = LoopTrack.Core;
            if (materials == null) return;
            track.AddComponent<MeshFilter>().sharedMesh = LoopTrack.Surface;
            track.AddComponent<MeshRenderer>().sharedMaterial = materials.Ramp;
        }

        void Build(in Vehicle vehicle, int index)
        {
            var body = new GameObject(vehicle.Kind.ToString()) { layer = Layers.World };
            body.transform.SetParent(root.transform, false);
            body.transform.SetLocalPositionAndRotation(vehicle.Start, Quaternion.Euler(0f, vehicle.Heading, 0f));
            foreach (Bounds part in vehicle.Boxes)
            {
                var box = body.AddComponent<BoxCollider>();
                (box.center, box.size) = (part.center, part.size);
            }
            if (materials != null) materials.Dress(body.transform, vehicle, index);
            if (vehicle.Speed == 0f) return;
            var rigid = body.AddComponent<Rigidbody>();
            rigid.isKinematic = true;
            if (materials != null) rigid.interpolation = RigidbodyInterpolation.Interpolate;
            traffic.Add((vehicle, rigid));
        }

        public void Destroy()
        {
            traffic.Clear();
            if (root == null) return;
            root.SetActive(false);   // Destroy is deferred to the end of the frame; stop colliding now
            UnityEngine.Object.Destroy(root);
            root = null;
        }

        // ---- moving traffic

        /// <summary>Puts every moving vehicle where it is after driving for so many seconds.</summary>
        public void RestartTraffic(float after = 0f)
        {
            trafficTime = after;
            foreach ((Vehicle vehicle, Rigidbody body) in traffic)
            {
                body.position = body.transform.position = Origin + Level.TrafficAt(vehicle, after);
                body.MovePosition(body.position);    // or it would still go where the step before had sent it
            }
        }

        /// <summary>Moves traffic on by one physics step. Vehicles that reach the end of the platform reappear at the other end.</summary>
        public void AdvanceTraffic(float dt)
        {
            if (traffic.Count == 0) return;
            trafficTime += dt;
            foreach ((Vehicle vehicle, Rigidbody body) in traffic)
            {
                Vector3 next = Origin + Level.TrafficAt(vehicle, trafficTime);
                if (Mathf.Abs(next.z - body.position.z) > Level.PlatformHalfSize.y) body.position = next; else body.MovePosition(next);
            }
        }

        /// <summary>A goal that rides on a vehicle, where it is now. Every other goal stays as it is.</summary>
        public Goal Now(in Goal goal) =>
            goal.Carrier == 0 || traffic[goal.Carrier - 1].body == null ? goal : goal.Moved(traffic[goal.Carrier - 1].body.position + goal.OnCarrier - goal.Point);

        /// <summary>Where a moving vehicle is, by its number as in Goal.Carrier: the point on the ground below its middle.</summary>
        public Vector3 VehicleAt(int number) => traffic[number - 1].body.position;

        /// <summary>The closest moving vehicle, if this level has any.</summary>
        public bool NearestTraffic(Vector3 position, out Vector3 at, out Vector3 velocity)
        {
            at = velocity = default;
            float nearest = float.MaxValue;
            foreach ((Vehicle vehicle, Rigidbody body) in traffic)
            {
                if (body == null) continue;    // the app is quitting: ML-Agents asks for one last observation
                Vector3 middle = body.position + Vector3.up * vehicle.Boxes[0].center.y;
                float distance = (middle - position).sqrMagnitude;
                if (distance >= nearest) continue;
                nearest = distance;
                at = middle;
                velocity = Quaternion.Euler(0f, vehicle.Heading, 0f) * Vector3.forward * vehicle.Speed;
            }
            return nearest < float.MaxValue;
        }

        // ---- limits

        public bool OutOfBounds(Vector3 position)
        {
            Vector3 p = position - Origin;
            Vector2 half = Level.PlatformHalfSize;
            return p.y < Level.FallBelow || p.y > Level.Ceiling
                || Mathf.Abs(p.x) > half.x + Level.Overhang || Mathf.Abs(p.z) > half.y + Level.Overhang;
        }

        /// <summary>Level distance to the platform edge ahead, to the right, behind and to the left. 0 when past the edge.</summary>
        public void EdgeDistances(Vector3 position, Vector3 forward, Span<float> result)
        {
            Vector2 p = new(position.x - Origin.x, position.z - Origin.z);
            Vector2 ahead = new(forward.x, forward.z);
            ahead = ahead.sqrMagnitude > 1e-6f ? ahead.normalized : Vector2.up;   // nose straight up or down: use +z
            Vector2 right = new(ahead.y, -ahead.x);
            result[0] = EdgeDistance(p, ahead);
            result[1] = EdgeDistance(p, right);
            result[2] = EdgeDistance(p, -ahead);
            result[3] = EdgeDistance(p, -right);
        }

        float EdgeDistance(Vector2 p, Vector2 direction)
        {
            Vector2 half = Level.PlatformHalfSize;
            if (Mathf.Abs(p.x) >= half.x || Mathf.Abs(p.y) >= half.y) return 0f;
            float x = Mathf.Abs(direction.x) < 1e-6f ? float.MaxValue : (Mathf.Sign(direction.x) * half.x - p.x) / direction.x;
            float z = Mathf.Abs(direction.y) < 1e-6f ? float.MaxValue : (Mathf.Sign(direction.y) * half.y - p.y) / direction.y;
            return Mathf.Min(x, z);
        }
    }
}
