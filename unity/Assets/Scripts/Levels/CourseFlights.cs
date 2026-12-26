using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;
using Random = Unity.Mathematics.Random;

namespace RocketCarRL
{
    /// <summary>
    /// Moments of drives that solved the whole course, flown by the scripted pilot and kept in configs/course_flights.csv (make course-flights). Practice on the
    /// course starts at one of them, nudged as far as there was room for. The small levels work such moments out with formulas; here that would take one for each
    /// of the obstacles and for every way between two of them. Only where a drive begins comes from the pilot: nobody is shown what it did next.
    /// </summary>
    public static class CourseFlights
    {
        public readonly struct Moment
        {
            public readonly Vector3 Position, Velocity, Spin;       // Spin in the car's frame, rad/s
            public readonly Quaternion Rotation;
            public readonly int Reached;                            // goals
            public readonly float Rolled;                           // radians that it has turned over since it left the floor
            public readonly bool OnWheels;                          // on whatever surface
            public readonly float Room;                             // 0 to 1: how much of a nudge there is room for

            public Moment(Vector3 position, Quaternion rotation, Vector3 velocity, Vector3 spin, int reached, float rolled, bool onWheels, float room = 0f) =>
                (Position, Rotation, Velocity, Spin, Reached, Rolled, OnWheels, Room) = (position, rotation, velocity, spin, reached, rolled, onWheels, room);

            public Moment With(float room) => new(Position, Rotation, Velocity, Spin, Reached, Rolled, OnWheels, room);
        }

        /// <summary>Nothing goes to plan: the same moment a little to the side, turned, faster or slower. A car on its wheels stays on its surface.</summary>
        public static EpisodeSetup Nudged(ref Random random, in Moment m)
        {
            float room = m.Room;
            float Off(ref Random r, float most) => r.NextFloat(-1f, 1f) * most * room;
            Quaternion turn;
            Vector3 shift, velocity, spin = m.Spin;
            if (m.OnWheels)
            {
                turn = Quaternion.Euler(0f, Off(ref random, 20f), 0f);
                shift = m.Rotation * Vector3.right * Off(ref random, 1.5f);
                velocity = (1f + room * random.NextFloat(-0.15f, 0.3f)) * (m.Rotation * turn * Quaternion.Inverse(m.Rotation) * m.Velocity);
            }
            else
            {
                turn = Quaternion.Euler(0f, Off(ref random, 25f), 0f) * Quaternion.Euler(Off(ref random, 12f), 0f, Off(ref random, 12f));
                shift = new Vector3(Off(ref random, 2f), Off(ref random, 1f), Off(ref random, 2f));
                velocity = m.Velocity + new Vector3(Off(ref random, 1.5f), Off(ref random, 1f), Off(ref random, 1.5f));
                spin += new Vector3(Off(ref random, 0.5f), Off(ref random, 0.5f), Off(ref random, 0.5f));
            }
            return new EpisodeSetup { Position = m.Position + shift, Rotation = m.Rotation * turn, Velocity = velocity, Spin = spin, Practice = true, Reached = m.Reached, Rolled = m.Rolled };
        }

        // ---- the file

        const string Header = "reached,x,y,z,qx,qy,qz,qw,vx,vy,vz,pitch,yaw,roll,rolled,wheels,room";
        static Moment[][] moments;      // for each obstacle of the course

        /// <summary>In the editor the file that everything is made from, in the app the copy that it carries.</summary>
        public static string File => Application.isEditor ? Path.Combine(Application.dataPath, "..", "..", "configs", "course_flights.csv") : Path.Combine(Application.streamingAssetsPath, "course_flights.csv");

        /// <summary>One moment of any drive, every obstacle as often as every other.</summary>
        public static Moment Any(ref Random random)
        {
            if (moments == null)
            {
                ILookup<string, Moment> all = Read(File).ToLookup(m => LevelCourse.Stages[m.Reached]);
                moments = LevelCourse.Obstacles.Select(o => all[o.name].ToArray()).ToArray();
            }
            Moment[] here = moments[random.NextInt(0, moments.Length)];
            return here[random.NextInt(0, here.Length)];
        }

        public static void Forget() => moments = null;

        public static IEnumerable<Moment> Read(string path) => System.IO.File.ReadLines(path).Skip(1).Select(line =>
        {
            float[] n = Array.ConvertAll(line.Split(','), cell => float.Parse(cell, CultureInfo.InvariantCulture));
            return new Moment(new Vector3(n[1], n[2], n[3]), new Quaternion(n[4], n[5], n[6], n[7]).normalized, new Vector3(n[8], n[9], n[10]), new Vector3(n[11], n[12], n[13]), (int)n[0], n[14], n[15] != 0f, n[16]);
        });

        public static void Write(string path, IEnumerable<Moment> flights)
        {
            static string Row(params float[] numbers) => string.Join(",", numbers.Select(n => Math.Round(n, 4).ToString("0.####", CultureInfo.InvariantCulture)));
            System.IO.File.WriteAllLines(path, flights.Select(m => Row(m.Reached, m.Position.x, m.Position.y, m.Position.z, m.Rotation.x, m.Rotation.y, m.Rotation.z, m.Rotation.w,
                m.Velocity.x, m.Velocity.y, m.Velocity.z, m.Spin.x, m.Spin.y, m.Spin.z, m.Rolled, m.OnWheels ? 1f : 0f, m.Room)).Prepend(Header));
        }

        // ---- recording

        const float Ahead = 0.6f;               // s that a nudged start has to stay clear of everything, if its driver did no more than the pilot did
        const int Tries = 60;

        /// <summary>
        /// Picks moments of one drive, given as one for every step, and finds out how much of a nudge each of them has room for: as much as leaves the car clear of
        /// everything for a while, on its own way and with what is left of the nudge. That is judged by the physics engine in the arena that the drive took place in.
        /// Most says where it must be less than that.
        /// </summary>
        public static IEnumerable<Moment> Pick(IReadOnlyList<Moment> drive, float dt, float apart, float turned, Func<Moment, float> most)
        {
            var random = new Random(1);
            Moment last = default;
            for (int i = 0; i < drive.Count; i++)
            {
                Moment m = drive[i];
                if (i > 0 && Vector3.Distance(m.Position, last.Position) < apart && Quaternion.Angle(m.Rotation, last.Rotation) < turned) continue;
                last = m;
                float room = 0f;
                foreach (float share in new[] { 1f, 0.75f, 0.5f, 0.35f, 0.2f, 0.1f })
                {
                    if (share > most(m)) continue;
                    bool clear = true;
                    for (int t = 0; t < Tries && clear; t++) clear = StaysClear(drive, i, Nudged(ref random, m.With(share)), dt);
                    if (!clear) continue;
                    room = share;
                    break;
                }
                yield return m.With(room);
            }
        }

        static bool StaysClear(IReadOnlyList<Moment> drive, int from, in EpisodeSetup start, float dt)
        {
            Moment m = drive[from];
            Quaternion turn = Quaternion.Inverse(m.Rotation) * start.Rotation;
            Vector3 shift = start.Position - m.Position, push = start.Velocity - m.Velocity;
            Vector3 aside = Quaternion.Inverse(m.Rotation) * shift, drift = Quaternion.Inverse(m.Rotation) * push;      // as the car sees it
            for (float t = 0f; t <= Ahead; t += 0.1f)
            {
                Moment then = drive[Mathf.Min(drive.Count - 1, from + Mathf.RoundToInt(t / dt))];
                Quaternion rotation = then.Rotation * turn;
                // On its wheels it goes along with the surface, which may be that of a loop. In the air it just flies on.
                Vector3 position = then.Position + (m.OnWheels ? then.Rotation * new Vector3(aside.x + drift.x * t, 0f, 0f) : shift + push * t);
                if (IsBlocked(position, rotation, then.OnWheels ? new Vector3(0.15f, 0f, 0.15f) : 0.15f * Vector3.one) || !HasFloor(position)) return false;
                if (m.OnWheels && then.OnWheels && !Stands(position, rotation)) return false;
            }
            return true;
        }

        static bool IsBlocked(Vector3 position, Quaternion rotation, Vector3 keep)
        {
            foreach (Bounds box in CarSpec.BodyBoxes)
                foreach (Collider c in Physics.OverlapBox(position + rotation * box.center, box.extents + keep, rotation, Layers.WorldMask, QueryTriggerInteraction.Ignore))
                    if ((c.excludeLayers & 1 << Layers.Car) == 0) return true;      // the surface of a loop is for wheels only
            return false;
        }

        static bool HasFloor(Vector3 position) => Physics.Raycast(position, Vector3.down, Level.Ceiling, Layers.WorldMask);

        static bool Stands(Vector3 position, Quaternion rotation) =>
            CarSpec.WheelMounts.All(wheel => Physics.Raycast(position + rotation * new Vector3(wheel.x, 0f, wheel.z), rotation * Vector3.down, CarSpec.RestHeight + 0.2f, Layers.WorldMask));
    }
}
