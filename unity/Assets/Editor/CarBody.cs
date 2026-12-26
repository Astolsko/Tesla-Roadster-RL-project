using System.Collections.Generic;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// The shape of the car: a low, wide two-seater whose glass roof runs back into the tail. A few curves along the
    /// car (how wide it is, how high the wings, bonnet and sills are) are swept into one smooth surface with openings
    /// cut round the wheels. An original design with sports-car proportions; no real model was copied.
    /// Everything is in the car's frame, in metres: x right, y up, z forward.
    /// </summary>
    public static class CarBody
    {
        // Materials of the finished mesh
        public const int Paint = 0, Glass = 1, Dark = 2, Metal = 3, Headlight = 4, Taillight = 5, Materials = 6;

        const float Nose = 2.06f, Tail = -2.04f;
        const float ArchRadius = CarSpec.WheelRadius + 0.05f, WellX = 0.57f;
        const float Squareness = 0.83f;             // 1 is an ellipse; less is boxier
        const int Across = 16, Skirt = 14;          // columns from wing to sill, and where the dark skirt starts

        /// <summary>Height of a wheel's centre when the car is parked.</summary>
        public const float WheelRest = CarSpec.WheelRadius - CarSpec.RestHeight;

        static AnimationCurve Curve(params float[] points)
        {
            var curve = new AnimationCurve();
            for (int i = 0; i < points.Length; i += 2) curve.AddKey(points[i], points[i + 1]);
            for (int i = 0; i < curve.length; i++) curve.SmoothTangents(i, 0f);
            return curve;
        }

        // Each curve is a list of z, value pairs from tail to nose.
        static readonly AnimationCurve
            Width = Curve(-2.04f, 0.83f, -1.8f, 0.905f, -1.25f, 0.955f, -0.6f, 0.905f, 0f, 0.875f, 0.6f, 0.9f, 1.25f, 0.945f, 1.65f, 0.905f, 1.9f, 0.8f, 2.06f, 0.66f),
            WidestAt = Curve(-2.04f, 0.16f, -1.25f, 0.1f, 0f, 0.03f, 1.25f, 0.02f, 2.06f, -0.06f),
            WingHeight = Curve(-2.04f, 0.43f, -1.9f, 0.412f, -1.65f, 0.4f, -1.25f, 0.405f, -0.6f, 0.34f, 0f, 0.295f, 0.6f, 0.285f, 1.15f, 0.318f, 1.45f, 0.295f, 1.75f, 0.2f, 1.95f, 0.085f, 2.06f, 0.01f),
            WingX = Curve(-2.04f, 0.62f, -1.25f, 0.71f, 0f, 0.7f, 1.25f, 0.69f, 1.8f, 0.58f, 2.06f, 0.42f),
            Middle = Curve(-2.04f, 0.45f, -1.9f, 0.42f, -1.65f, 0.395f, -1.2f, 0.4f, -0.5f, 0.33f, 0.5f, 0.31f, 0.95f, 0.28f, 1.3f, 0.215f, 1.7f, 0.115f, 1.95f, 0.03f, 2.06f, -0.02f),
            SillHeight = Curve(-2.04f, -0.09f, -1.8f, -0.19f, -1.55f, -0.255f, -1.2f, -0.27f, 1.25f, -0.27f, 1.55f, -0.25f, 1.8f, -0.205f, 2.06f, -0.15f),
            // Glass roof
            RoofHeight = Curve(-1.86f, 0.4f, -1.6f, 0.44f, -1.2f, 0.545f, -0.8f, 0.638f, -0.45f, 0.684f, -0.15f, 0.69f, 0.15f, 0.645f, 0.45f, 0.54f, 0.75f, 0.41f, 1f, 0.3f, 1.12f, 0.262f),
            RoofWidth = Curve(-1.86f, 0.34f, -1.5f, 0.47f, -1.1f, 0.59f, -0.6f, 0.68f, 0f, 0.71f, 0.5f, 0.67f, 0.85f, 0.6f, 1.12f, 0.56f),
            // The painted arch between side window and roof, as a share of the way up to the middle of the roof
            ArchLow = Curve(-1.86f, 0f, -1.1f, 0f, -0.98f, 0.05f, -0.8f, 0.27f, -0.5f, 0.47f, -0.15f, 0.53f, 0.2f, 0.48f, 0.5f, 0.32f, 0.72f, 0.09f, 0.8f, 0f, 1.12f, 0f),
            ArchHigh = Curve(-1.86f, 0.55f, -1.3f, 0.56f, -0.9f, 0.57f, -0.5f, 0.6f, -0.15f, 0.61f, 0.2f, 0.565f, 0.5f, 0.42f, 0.72f, 0.2f, 0.9f, 0.06f, 1.12f, 0.02f);

        /// <summary>
        /// A point on the right half of the shell. Across runs from -1 at the centre line through 0 on top of the wing
        /// and 1 at the widest point to 2 at the sill.
        /// </summary>
        static Vector3 Shell(float z, float across)
        {
            float width = Width.Evaluate(z), widest = WidestAt.Evaluate(z), wing = WingHeight.Evaluate(z), wingX = WingX.Evaluate(z);
            float x, y;
            if (across < 0f)
            {
                float s = across + 1f;
                (x, y) = (wingX * s, Mathf.Lerp(Middle.Evaluate(z), wing, s * s * (3f - 2f * s)));
            }
            else if (across < 1f)
            {
                float a = across * Mathf.PI / 2f;
                x = wingX + (width - wingX) * Power(Mathf.Sin(a), Squareness);
                y = widest + (wing - widest) * Power(Mathf.Cos(a), Squareness);
            }
            else
            {
                float t = across - 1f;
                (x, y) = (width - 0.055f * t * t, Mathf.Lerp(widest, SillHeight.Evaluate(z), t));
            }
            // Round off both ends: the last few centimetres close down to a line.
            (float open, float line) = z > Nose - 0.2f ? (Closing((z - Nose + 0.2f) / 0.2f), -0.09f) : (Closing((Tail + 0.07f - z) / 0.07f), 0.14f);
            return new Vector3(x * Mathf.Lerp(0.9f, 1f, open), line + (y - line) * open, z);
        }

        // The cosine of a right angle comes out just below zero, and a power of that is not a number.
        static float Power(float value, float exponent) => Mathf.Pow(Mathf.Max(0f, value), exponent);

        static float Closing(float q) => q <= 0f ? 1f : Mathf.Sqrt(Mathf.Max(0f, 1f - q * q));

        static SurfacePoint ShellPoint(float z, float across)
        {
            const float dz = 0.003f, da = 0.006f;
            Vector3 along = Shell(Mathf.Min(z + dz, Nose), across) - Shell(Mathf.Max(z - dz, Tail), across);
            Vector3 over = Shell(z, Mathf.Min(across + da, 2f)) - Shell(z, Mathf.Max(across - da, -1f));
            Vector3 facing = Vector3.Cross(along, over);
            if (over.sqrMagnitude < 1e-9f) facing = z > 0f ? Vector3.forward : Vector3.back;   // the closed ends
            if (across <= -1f) facing.x = 0f;                                                  // no crease down the middle
            return new SurfacePoint(Shell(z, across), facing);
        }

        /// <summary>Height of the shell at a distance from the centre line, inside the wings.</summary>
        static float ShellTop(float z, float x)
        {
            float s = Mathf.Clamp01(x / WingX.Evaluate(z));
            return Mathf.Lerp(Middle.Evaluate(z), WingHeight.Evaluate(z), s * s * (3f - 2f * s));
        }

        readonly struct Station
        {
            public readonly float Z, Lowest;   // Lowest: how far down the side the shell goes here, 2 being the sill
            public readonly bool InArch;

            public Station(float z, float? wheelZ = null)
            {
                Z = z;
                InArch = wheelZ.HasValue;
                Lowest = 2f;
                if (!InArch) return;
                float off = z - wheelZ.Value, y = WheelRest + Mathf.Sqrt(Mathf.Max(0f, ArchRadius * ArchRadius - off * off));
                float widest = WidestAt.Evaluate(z), wing = WingHeight.Evaluate(z);
                Lowest = y > widest
                    ? Mathf.Acos(Power((y - widest) / (wing - widest), 1f / Squareness)) / (Mathf.PI / 2f)
                    : 1f + (widest - y) / (widest - SillHeight.Evaluate(z));
            }
        }

        static List<Station> Stations()
        {
            var list = new List<Station>();
            void Even(float from, float to)
            {
                int n = Mathf.CeilToInt((to - from) / 0.06f);
                for (int i = 0; i <= n; i++) list.Add(new Station(Mathf.Lerp(from, to, i / (float)n)));
            }
            void Arch(float wheelZ)
            {
                const int n = 20;
                for (int i = 0; i <= n; i++) list.Add(new Station(wheelZ - ArchRadius * Mathf.Cos(Mathf.PI * i / n), wheelZ));
            }
            float rear = CarSpec.WheelMounts[2].z, front = CarSpec.WheelMounts[0].z;
            for (int i = 8; i > 0; i--) list.Add(new Station(Tail + 0.07f - 0.07f * Mathf.Sin(Mathf.PI / 2f * i / 8)));
            Even(Tail + 0.07f, rear - ArchRadius);
            Arch(rear);
            Even(rear + ArchRadius, front - ArchRadius);
            Arch(front);
            Even(front + ArchRadius, Nose - 0.2f);
            for (int i = 1; i <= 12; i++) list.Add(new Station(Nose - 0.2f + 0.2f * Mathf.Sin(Mathf.PI / 2f * i / 12)));
            return list;
        }

        // ---- glass roof

        /// <summary>A point on the right half of the roof: up is 0 where it meets the shell and 1 on the centre line.</summary>
        static Vector3 Canopy(float z, float up)
        {
            float a = up * Mathf.PI / 2f;
            float width = RoofWidth.Evaluate(z) * Closing((z - 0.84f) / 0.28f);
            float foot = ShellTop(z, width) - 0.012f, height = Mathf.Max(0f, RoofHeight.Evaluate(z) - foot);
            return new Vector3(width * Power(Mathf.Cos(a), 0.8f), foot + height * Power(Mathf.Sin(a), 0.8f), z);
        }

        static SurfacePoint CanopyPoint(float z, float up)
        {
            const float dz = 0.004f, du = 0.006f;
            Vector3 along = Canopy(Mathf.Min(z + dz, 1.119f), up) - Canopy(Mathf.Max(z - dz, -1.86f), up);
            Vector3 over = Canopy(z, Mathf.Min(up + du, 1f)) - Canopy(z, Mathf.Max(up - du, 0f));
            Vector3 facing = Vector3.Cross(over, along);
            if (facing.sqrMagnitude < 1e-12f) facing = Vector3.up;
            if (up >= 1f) facing.x = 0f;
            return new SurfacePoint(Canopy(z, up), facing);
        }

        // ---- the whole body

        public static Mesh Build()
        {
            var mesh = new MeshBuilder(Materials);
            List<Station> stations = Stations();
            const int over = 8;
            float Column(int s, int c) => c <= over ? c / (float)over - 1f : stations[s].Lowest * (c - over) / Across;
            mesh.Sheet(stations.Count, over + Across + 1, (s, c) => ShellPoint(stations[s].Z, Column(s, c)),
                (s, c) => c >= over + Skirt && !stations[s].InArch && !stations[s + 1].InArch ? Dark : Paint, bothSides: true);

            // Floor, narrower between the wheels
            mesh.Sheet(Dark, stations.Count, 2, (s, c) =>
            {
                Vector3 sill = Shell(stations[s].Z, 2f);
                return new SurfacePoint(new Vector3(c == 0 ? 0f : stations[s].InArch ? WellX : sill.x, sill.y, sill.z), Vector3.down);
            }, bothSides: true);
            foreach (float wheelZ in new[] { CarSpec.WheelMounts[0].z, CarSpec.WheelMounts[2].z }) WheelWell(mesh, stations, wheelZ);
            Roof(mesh);
            Details(mesh);
            return mesh.Build("Car body");
        }

        static void WheelWell(MeshBuilder mesh, List<Station> stations, float wheelZ)
        {
            List<Station> arch = stations.FindAll(s => s.InArch && Mathf.Abs(s.Z - wheelZ) < 0.5f);
            var centre = new Vector3(0f, WheelRest, wheelZ);
            Vector3 Edge(int i) => Shell(arch[i].Z, arch[i].Lowest);
            mesh.Sheet(Dark, arch.Count, 2, (i, c) =>
            {
                Vector3 edge = Edge(i);
                Vector3 inward = centre - edge;
                inward.x = 0f;
                return new SurfacePoint(new Vector3(c == 0 ? edge.x : WellX, edge.y, edge.z), inward);
            }, bothSides: true);
            mesh.Sheet(Dark, arch.Count, 2, (i, c) =>
                new SurfacePoint(new Vector3(WellX, c == 0 ? Edge(i).y : CarSpec.Underside, arch[i].Z), Vector3.right), bothSides: true);
            foreach (int end in new[] { 0, arch.Count - 1 })
            {
                Vector3 top = Edge(end), bottom = Shell(top.z, 2f);
                mesh.Sheet(Dark, 2, 2, (r, c) => new SurfacePoint(
                    new Vector3(c == 0 ? WellX : r == 0 ? top.x : bottom.x, r == 0 ? top.y : bottom.y, top.z),
                    end == 0 ? Vector3.forward : Vector3.back), bothSides: true);
            }
        }

        static void Roof(MeshBuilder mesh)
        {
            var rows = new List<float>();
            for (int i = 0; i <= 48; i++) rows.Add(Mathf.Lerp(-1.86f, 0.84f, i / 48f));
            for (int i = 1; i <= 10; i++) rows.Add(0.84f + 0.279f * Mathf.Sin(Mathf.PI / 2f * i / 10));
            const int window = 6, arch = 3, top = 9;
            float Up(float z, int c)
            {
                float low = Mathf.Max(0f, ArchLow.Evaluate(z)), high = Mathf.Max(low + 0.004f, ArchHigh.Evaluate(z));
                if (c <= window) return low * c / window;
                if (c <= window + arch) return Mathf.Lerp(low, high, (c - window) / (float)arch);
                return Mathf.Lerp(high, 1f, (c - window - arch) / (float)top);
            }
            mesh.Sheet(rows.Count, window + arch + top + 1, (r, c) => CanopyPoint(rows[r], Up(rows[r], c)),
                (_, c) => c >= window && c < window + arch ? Paint : Glass, bothSides: true);
        }

        static void Details(MeshBuilder mesh)
        {
            // Slim headlights swept back over the wings
            mesh.Sheet(Headlight, 12, 4, (r, c) =>
            {
                float s = r / 11f;
                float across = Mathf.Lerp(-0.32f, 0.44f, s) + (c / 3f - 0.5f) * 0.17f * Mathf.Sqrt(1f - s * s * 0.98f);
                return ShellPoint(Mathf.Lerp(1.935f, 1.6f, s * s * 0.45f + s * 0.55f), across).Raised(0.004f);
            }, bothSides: true);

            // Panel gaps of the door
            void Gap(float z0, float across0, float z1, float across1)
            {
                mesh.Sheet(Dark, 14, 2, (r, c) =>
                {
                    float s = r / 13f, side = c == 0 ? -0.004f : 0.004f;
                    bool upright = Mathf.Abs(z1 - z0) < 0.4f;
                    return ShellPoint(Mathf.Lerp(z0, z1, s) + (upright ? side : 0f), Mathf.Lerp(across0, across1, s) + (upright ? 0f : 5f * side)).Raised(0.002f);
                }, bothSides: true);
            }
            Gap(0.66f, 0.1f, 0.6f, 1.72f);
            Gap(-0.6f, 0.1f, -0.52f, 1.72f);
            Gap(0.6f, 1.72f, -0.52f, 1.72f);

            // Air intake under the nose
            mesh.Box(Dark, new Vector3(0f, -0.125f, 1.98f), new Vector3(0.95f, 0.045f, 0.12f), default, 0.86f);

            // Tail: a light across the full width, and the diffuser with its fins
            mesh.Box(Dark, new Vector3(0f, 0.285f, -2.018f), new Vector3(1.5f, 0.07f, 0.05f));
            mesh.Box(Taillight, new Vector3(0f, 0.293f, -2.036f), new Vector3(1.42f, 0.026f, 0.03f));
            mesh.Box(Dark, new Vector3(0f, -0.1f, -1.95f), new Vector3(1.24f, 0.17f, 0.16f));
            foreach (float x in new[] { 0.3f, 0.5f }) mesh.Box(Dark, new Vector3(x, -0.15f, -1.95f), new Vector3(0.02f, 0.13f, 0.26f), default, 1f, 1f, true);

            // Mirrors
            mesh.Sheet(Paint, 9, 13, (r, c) =>
            {
                float a = Mathf.PI * r / 8f, b = 2f * Mathf.PI * c / 12f;
                var n = new Vector3(Mathf.Sin(a) * Mathf.Cos(b), Mathf.Cos(a), Mathf.Sin(a) * Mathf.Sin(b));
                return new SurfacePoint(new Vector3(0.835f, 0.375f, 0.5f) + Vector3.Scale(n, new Vector3(0.075f, 0.038f, 0.055f)), Vector3.Scale(n, new Vector3(1f, 2f, 1.4f)));
            }, bothSides: true);
            mesh.Box(Dark, new Vector3(0.755f, 0.335f, 0.51f), new Vector3(0.14f, 0.018f, 0.04f), Quaternion.Euler(0f, 0f, 24f), 1f, 1f, true);

            // Thruster nozzles: one under each corner and the large one at the back
            foreach (float z in new[] { 1.76f, -1.76f })
                foreach (float x in new[] { -0.62f, 0.62f })
                    Nozzle(mesh, new Vector3(x, Shell(z, 2f).y + 0.02f, z), Vector3.down, 0.1f, 0.05f);
            Nozzle(mesh, MainNozzle, Vector3.back, 0.165f, 0.1f);
        }

        public static readonly Vector3 MainNozzle = new(0f, 0.07f, -2f);

        /// <summary>Where a corner's flame starts. Drawn a little inside the true thrust point, under the bodywork.</summary>
        public static Vector3 CornerNozzle(int corner)
        {
            float z = Mathf.Sign(CarSpec.Corners[corner].z) * 1.76f;
            return new Vector3(Mathf.Sign(CarSpec.Corners[corner].x) * 0.62f, Shell(z, 2f).y - 0.03f, z);
        }

        static void Nozzle(MeshBuilder mesh, Vector3 at, Vector3 direction, float radius, float length)
        {
            mesh.Turned(Metal, at, direction, 24, false, new Vector2(0.8f * radius, 0f), new Vector2(radius, length), new Vector2(0.86f * radius, length));
            mesh.Turned(Dark, at, direction, 24, false, new Vector2(0.86f * radius, length), new Vector2(0.55f * radius, 0.1f * length), new Vector2(0.001f, 0.1f * length));
        }

        // ---- wheel

        public const int Tyre = 0, Rim = 1, Well = 2, WheelMaterials = 3;
        public const float FrontTyreWidth = 0.2f, RearTyreWidth = 0.23f;

        /// <summary>A wheel round the x axis with its outer face towards +x. Spokes make the spin visible.</summary>
        public static Mesh BuildWheel(float width)
        {
            var mesh = new MeshBuilder(WheelMaterials);
            float r = CarSpec.WheelRadius, w = width / 2f, bead = 0.77f * r;
            mesh.Turned(Tyre, Vector3.zero, Vector3.right, 40, true, new Vector2(bead, -w * 0.92f), new Vector2(0.88f * r, -w), new Vector2(0.965f * r, -w * 0.9f),
                new Vector2(r, -w * 0.62f), new Vector2(r, w * 0.62f), new Vector2(0.965f * r, w * 0.9f), new Vector2(0.88f * r, w), new Vector2(bead, w * 0.92f));
            mesh.Turned(Rim, Vector3.zero, Vector3.right, 40, false, new Vector2(bead, w * 0.92f), new Vector2(0.71f * r, w * 0.9f), new Vector2(0.69f * r, w * 0.55f));
            mesh.Turned(Well, Vector3.zero, Vector3.right, 40, false, new Vector2(0.69f * r, w * 0.55f), new Vector2(0.69f * r, w * 0.1f), new Vector2(0.001f, w * 0.1f));
            mesh.Turned(Well, Vector3.zero, Vector3.left, 40, false, new Vector2(bead, w * 0.92f), new Vector2(0.001f, w * 0.9f));
            mesh.Turned(Rim, Vector3.zero, Vector3.right, 24, false, new Vector2(0.17f * r, w * 0.5f), new Vector2(0.15f * r, w * 0.92f), new Vector2(0.001f, w * 0.92f));
            for (int i = 0; i < 10; i++)
            {
                float turn = 36f * (i / 2) * 2f + (i % 2 == 0 ? -9f : 9f);
                Quaternion spin = Quaternion.Euler(turn, 0f, 0f);
                mesh.Box(Rim, spin * new Vector3(w * 0.74f, 0f, 0.43f * r), new Vector3(0.022f, 0.032f, 0.58f * r), spin, 1f, 0.75f);
            }
            return mesh.Build($"Wheel {width}");
        }
    }
}
