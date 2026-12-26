using System.Collections.Generic;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// The track of a loop, with the middle of its way in at the origin: a smooth surface for the wheels and, a little behind it, a core for the body.
    /// The physics engine looks for contacts ahead of a fast car. On a curved track it found some where there were none: the nose, sliding along a hand's
    /// breadth above the surface, struck the next seam like a wall. So the body does not feel the surface. A car that really crashes into the track is
    /// stopped by the core.
    /// </summary>
    public static class LoopTrack
    {
        public const float Thickness = 0.4f;        // m
        const float CoreBehind = 0.25f;             // m behind the surface; on a good drive the nose never comes closer to it than 0.2 m
        const int Pieces = 90;
        const float Lead = 1f, Under = 0.05f;       // m: before its way in and behind its way out the track dips below the floor, so that no edge is left there

        static Mesh surface, core;

        /// <summary>What is seen, and what wheels and rays touch. Every loop has the same one.</summary>
        public static Mesh Surface => surface != null ? surface : surface = Build(0f, Thickness);

        /// <summary>What the body of a car can hit.</summary>
        public static Mesh Core => core != null ? core : core = Build(CoreBehind, Thickness);

        /// <summary>Two depths behind the surface, in m: where it begins and where it ends.</summary>
        static Mesh Build(float front, float back)
        {
            var middles = new List<Vector3> { new(0f, -Under, -Lead) };
            var inwards = new List<Vector3> { Vector3.up };
            for (int i = 0; i <= Pieces; i++)
            {
                (Vector3 point, Vector3 inward) = Level.OnLoop(0f, 0f, i / (float)Pieces);
                middles.Add(point);
                inwards.Add(inward);
            }
            middles.Add(new Vector3(Level.LoopShift, -Under, Lead));
            inwards.Add(Vector3.up);

            var vertices = new List<Vector3>();
            var normals = new List<Vector3>();
            var tiles = new List<Vector2>();
            var triangles = new List<int>();
            // Every cross-section lies along x. So each piece is flat, and the seams between them are the only bends.
            Vector3 half = Level.LoopWidth / 2f * Vector3.right;
            Vector3 Corner(int i, bool right, bool inside) => middles[i] + (right ? half : -half) - (inside ? front : back) * inwards[i];

            void Side(bool rightA, bool insideA, bool rightB, bool insideB, System.Func<int, Vector3> normal)
            {
                int first = vertices.Count;
                float along = 0f;
                for (int i = 0; i < middles.Count; i++)
                {
                    Vector3 a = Corner(i, rightA, insideA), b = Corner(i, rightB, insideB);
                    if (i > 0) along += Vector3.Distance(middles[i], middles[i - 1]);
                    vertices.Add(a);
                    vertices.Add(b);
                    normals.Add(normal(i));
                    normals.Add(normal(i));
                    tiles.Add(new Vector2(0f, along) / MaterialSet.TileSize);
                    tiles.Add(new Vector2(Vector3.Distance(a, b), along) / MaterialSet.TileSize);
                }
                for (int i = 0; i < middles.Count - 1; i++) Quad(first + 2 * i, first + 2 * i + 1, first + 2 * i + 2, first + 2 * i + 3);
            }

            // Two triangles that are seen, and touched, from the side that the normal of the first corner points to
            void Quad(int a, int b, int c, int d)
            {
                bool turned = Vector3.Dot(Vector3.Cross(vertices[b] - vertices[a], vertices[c] - vertices[a]), normals[a]) < 0f;
                triangles.AddRange(turned ? new[] { a, c, b, b, c, d } : new[] { a, b, c, b, d, c });
            }

            void End(int i, Vector3 outwards)
            {
                int first = vertices.Count;
                foreach ((bool right, bool inside) in new[] { (false, true), (true, true), (false, false), (true, false) })
                {
                    vertices.Add(Corner(i, right, inside));
                    normals.Add(outwards);
                    tiles.Add(Vector2.zero);
                }
                Quad(first, first + 1, first + 2, first + 3);
            }

            Side(false, true, true, true, i => inwards[i]);
            Side(false, false, true, false, i => -inwards[i]);
            Side(false, true, false, false, _ => Vector3.left);
            Side(true, true, true, false, _ => Vector3.right);
            End(0, Vector3.back);
            End(middles.Count - 1, Vector3.forward);

            var shape = new Mesh { name = "Loop" };
            shape.SetVertices(vertices);
            shape.SetNormals(normals);
            shape.SetUVs(0, tiles);
            shape.SetTriangles(triangles, 0);
            shape.RecalculateBounds();
            return shape;
        }
    }
}
