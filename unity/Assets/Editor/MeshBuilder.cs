using System;
using System.Collections.Generic;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>A point on a surface and the direction it faces.</summary>
    public readonly struct SurfacePoint
    {
        public readonly Vector3 At, Facing;

        public SurfacePoint(Vector3 at, Vector3 facing)
        {
            At = at;
            Facing = facing.normalized;
        }

        public SurfacePoint Raised(float by) => new(At + Facing * by, Facing);
        public SurfacePoint Mirrored => new(new Vector3(-At.x, At.y, At.z), new Vector3(-Facing.x, Facing.y, Facing.z));
    }

    /// <summary>
    /// Collects one mesh made of several materials. Triangles are turned to face the way their points do, so callers
    /// never have to think about winding order.
    /// </summary>
    public sealed class MeshBuilder
    {
        readonly List<Vector3> vertices = new(), normals = new();
        readonly List<int>[] triangles;

        public MeshBuilder(int materials)
        {
            triangles = new List<int>[materials];
            for (int i = 0; i < materials; i++) triangles[i] = new List<int>();
        }

        int Add(in SurfacePoint p)
        {
            if (float.IsNaN(p.At.sqrMagnitude) || float.IsNaN(p.Facing.sqrMagnitude)) throw new ArithmeticException($"Invalid point {p.At}, facing {p.Facing}");
            vertices.Add(p.At);
            normals.Add(p.Facing);
            return vertices.Count - 1;
        }

        void Triangle(int material, int a, int b, int c)
        {
            Vector3 face = Vector3.Cross(vertices[b] - vertices[a], vertices[c] - vertices[a]);
            if (face.sqrMagnitude < 1e-14f) return;
            bool turned = Vector3.Dot(face, normals[a] + normals[b] + normals[c]) < 0f;
            triangles[material].AddRange(turned ? new[] { a, c, b } : new[] { a, b, c });
        }

        /// <summary>A smooth sheet of rows x columns points. The material can differ from cell to cell.</summary>
        public void Sheet(int rows, int columns, Func<int, int, SurfacePoint> at, Func<int, int, int> material, bool bothSides = false)
        {
            foreach (bool mirrored in bothSides ? new[] { false, true } : new[] { false })
            {
                var index = new int[rows, columns];
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < columns; c++)
                        index[r, c] = Add(mirrored ? at(r, c).Mirrored : at(r, c));
                for (int r = 0; r < rows - 1; r++)
                    for (int c = 0; c < columns - 1; c++)
                    {
                        Triangle(material(r, c), index[r, c], index[r + 1, c], index[r + 1, c + 1]);
                        Triangle(material(r, c), index[r, c], index[r + 1, c + 1], index[r, c + 1]);
                    }
            }
        }

        public void Sheet(int material, int rows, int columns, Func<int, int, SurfacePoint> at, bool bothSides = false) =>
            Sheet(rows, columns, at, (_, _) => material, bothSides);

        /// <summary>A profile of (radius, position along the axis) turned round an axis. Sharp profiles keep hard edges.</summary>
        public void Turned(int material, Vector3 centre, Vector3 axis, int sides, bool smooth, params Vector2[] profile)
        {
            axis.Normalize();
            Vector3 u = Vector3.Cross(axis, Mathf.Abs(axis.y) < 0.9f ? Vector3.up : Vector3.right).normalized, v = Vector3.Cross(axis, u);
            Vector3 Radial(int i) => Mathf.Cos(2f * Mathf.PI * i / sides) * u + Mathf.Sin(2f * Mathf.PI * i / sides) * v;
            Vector2 Side(int k)   // outward normal of one profile segment, as (radial, axial)
            {
                Vector2 along = profile[k + 1] - profile[k];
                return new Vector2(along.y, -along.x).normalized;
            }
            for (int k = 0; k < profile.Length - 1; k++)
            {
                int segment = k;
                Sheet(material, 2, sides + 1, (end, i) =>
                {
                    int p = segment + end;
                    Vector2 n = Side(segment);
                    if (smooth && end == 0 && segment > 0) n += Side(segment - 1);
                    if (smooth && end == 1 && segment < profile.Length - 2) n += Side(segment + 1);
                    Vector3 radial = Radial(i);
                    return new SurfacePoint(centre + radial * profile[p].x + axis * profile[p].y, radial * n.x + axis * n.y);
                });
            }
        }

        /// <summary>A box, or a wedge if its two ends (at -z and +z) differ in width and height.</summary>
        public void Box(int material, Vector3 centre, Vector3 size, Quaternion rotation = default, float farScaleX = 1f, float farScaleY = 1f, bool bothSides = false)
        {
            if (rotation == default) rotation = Quaternion.identity;
            Vector3 Corner(int i)
            {
                float far = (i & 4) != 0 ? 1f : 0f;
                var local = new Vector3(
                    ((i & 1) != 0 ? 0.5f : -0.5f) * size.x * Mathf.Lerp(1f, farScaleX, far),
                    ((i & 2) != 0 ? 0.5f : -0.5f) * size.y * Mathf.Lerp(1f, farScaleY, far),
                    (far - 0.5f) * size.z);
                return centre + rotation * local;
            }
            foreach (int[] face in new[] { new[] { 0, 1, 2, 3 }, new[] { 4, 5, 6, 7 }, new[] { 0, 1, 4, 5 }, new[] { 2, 3, 6, 7 }, new[] { 0, 2, 4, 6 }, new[] { 1, 3, 5, 7 } })
            {
                Vector3 middle = (Corner(face[0]) + Corner(face[1]) + Corner(face[2]) + Corner(face[3])) / 4f;
                Vector3 facing = Vector3.Cross(Corner(face[1]) - Corner(face[0]), Corner(face[2]) - Corner(face[0]));
                if (Vector3.Dot(facing, middle - centre) < 0f) facing = -facing;
                Sheet(material, 2, 2, (r, c) => new SurfacePoint(Corner(face[2 * r + c]), facing), bothSides);
            }
        }

        public Mesh Build(string name)
        {
            var mesh = new Mesh { name = name, subMeshCount = triangles.Length };
            mesh.SetVertices(vertices);
            mesh.SetNormals(normals);
            for (int i = 0; i < triangles.Length; i++) mesh.SetTriangles(triangles[i], i);
            mesh.RecalculateBounds();
            return mesh;
        }
    }
}
