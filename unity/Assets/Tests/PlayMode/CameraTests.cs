using System;
using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using UnityEngine;

namespace RocketCarRL.Tests
{
    /// <summary>Looking around: what dragging, scrolling and the ready-made views do to the camera.</summary>
    public sealed class CameraTests
    {
        const float Dt = 1f / 60f;
        ViewCamera view;
        Camera lens;
        Transform car;
        Arena arena;

        [SetUp]
        public void Build()
        {
            Layers.ApplyCollisionMatrix();
            arena = new Arena(new ProvingGround());
            car = new GameObject("Car").transform;
            car.position = new Vector3(0f, CarSpec.RestHeight, 0f);
            view = new GameObject("Camera").AddComponent<Camera>().gameObject.AddComponent<ViewCamera>();
            lens = view.GetComponent<Camera>();
            lens.aspect = 16f / 9f;
            view.Show(CameraView.Chase);
            view.Follow(car);
        }

        [TearDown]
        public void Clear()
        {
            UnityEngine.Object.DestroyImmediate(view.gameObject);
            UnityEngine.Object.DestroyImmediate(car.gameObject);
            arena.Destroy();
        }

        void Watch(float seconds, Action everyFrame = null)
        {
            for (int i = 0; i < Mathf.RoundToInt(seconds / Dt); i++)
            {
                everyFrame?.Invoke();
                view.Advance(Dt);
            }
        }

        [Test]
        public void TheCameraAtTheTrackMovesOnWhenAWallHidesTheCar()
        {
            view.Show(CameraView.Trackside);
            Watch(0.2f);
            Vector3 stand = view.transform.position;
            Watch(1f);
            Assert.AreEqual(stand, view.transform.position, "it stays where it is while it can see the car");
            var wall = GameObject.CreatePrimitive(PrimitiveType.Cube);
            wall.layer = Layers.World;
            wall.transform.SetPositionAndRotation((stand + car.position) / 2f, Quaternion.LookRotation(stand - car.position));
            wall.transform.localScale = new Vector3(8f, 8f, 0.5f);
            Physics.SyncTransforms();
            Watch(0.2f);
            Assert.IsFalse(Physics.Linecast(view.transform.position, car.position + 0.5f * Vector3.up, Layers.WorldMask), "the car can be seen again");
            UnityEngine.Object.DestroyImmediate(wall);
        }

        [Test]
        public void TheViewFromAboveShowsTheWholePlatformAndLeavesRoomForText([ValueSource(typeof(Level), nameof(Level.Ids))] string id)
        {
            Vector2 half = Level.Create(id).PlatformHalfSize;
            view.Overlook(Vector3.zero, half);
            float lowest = 1f, highest = 0f, left = 1f, right = 0f;
            foreach (Vector3 corner in new[] { new Vector3(half.x, 0f, half.y), new Vector3(-half.x, 0f, half.y), new Vector3(half.x, 0f, -half.y), new Vector3(-half.x, 0f, -half.y) })
            {
                Vector3 seen = lens.WorldToViewportPoint(corner);
                Assert.IsTrue(seen.z > 0f && seen.x is > 0f and < 1f && seen.y is > 0f and < 0.88f, $"{corner} is at {seen}");
                (lowest, highest) = (Mathf.Min(lowest, seen.y), Mathf.Max(highest, seen.y));
                (left, right) = (Mathf.Min(left, seen.x), Mathf.Max(right, seen.x));
            }
            Assert.IsTrue(highest - lowest > 0.6f || right - left > 0.8f, $"and it is not needlessly far away: {right - left:0.00} of the width, {highest - lowest:0.00} of the height");
        }

        [Test]
        public void TheViewOfTheCourseShowsEveryObstacleAndTheStart()
        {
            var course = new LevelCourse();
            var (at, yaw, pitch, distance) = course.Overview.Value;
            view.Overlook(at, yaw, pitch, distance);
            var random = Unity.Mathematics.Random.CreateFromIndex(1);
            var places = new List<Vector3>();
            for (int i = 0; i < 50; i++)
            {
                EpisodeSetup setup = course.Sample(ref random, 1f);
                places.Add(setup.Position);
                if (i == 0) places.AddRange(Array.ConvertAll(setup.Goals, goal => goal.Point));
            }
            places.AddRange(CourseFlights.Read(CourseFlights.File).Select(moment => moment.Position));       // everywhere that a car goes on a good drive
            foreach (Vector3 place in places)
            {
                Vector3 seen = lens.WorldToViewportPoint(place);
                Assert.IsTrue(seen.z > 0f && seen.x is > 0.02f and < 0.98f && seen.y is > 0.04f and < 0.88f, $"{place} is at {seen}");
            }
        }

        static float Bearing(Vector3 direction) => Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg;

        [Test]
        public void DraggingSwingsTheCameraRoundTheCar()
        {
            float before = Bearing(view.transform.forward), distance = Vector3.Distance(view.transform.position, car.position);
            view.Steer(new CameraInput { Drag = new Vector2(0.5f, 0f) }, Dt);
            view.Advance(Dt);
            Assert.AreEqual(90f, Mathf.DeltaAngle(before, Bearing(view.transform.forward)), 1f, "half the window's height is a quarter turn");
            Assert.AreEqual(distance, Vector3.Distance(view.transform.position, car.position), 0.3f);
            float low = view.transform.position.y;
            view.Steer(new CameraInput { Drag = new Vector2(0f, -0.2f) }, Dt);
            view.Advance(Dt);
            Assert.Greater(view.transform.position.y, low + 1f, "dragging down looks from higher up");
            Watch(3f);
            Assert.AreEqual(90f, Mathf.DeltaAngle(before, Bearing(view.transform.forward)), 1f, "and it stays there");
        }

        [Test]
        public void ScrollingMovesCloserAndFurtherWithinLimits()
        {
            float start = Vector3.Distance(view.transform.position, car.position);
            view.Steer(new CameraInput { Zoom = 3f }, Dt);
            view.Advance(Dt);
            Assert.Less(Vector3.Distance(view.transform.position, car.position), start - 1f);
            view.Steer(new CameraInput { Zoom = 500f }, Dt);
            view.Advance(Dt);
            Assert.Greater(Vector3.Distance(view.transform.position, car.position), 2f, "never inside the car");
            view.Steer(new CameraInput { Zoom = -500f }, Dt);
            view.Steer(new CameraInput { Drag = new Vector2(0f, -0.3f) }, Dt);
            view.Advance(Dt);
            Assert.That(Vector3.Distance(view.transform.position, car.position), Is.InRange(100f, 170f));
        }

        [Test]
        public void EveryViewKeepsTheCarInThePicture([Values] CameraView angle, [Values(false, true)] bool onTheCeiling)
        {
            view.Show(angle);
            car.SetPositionAndRotation(onTheCeiling ? new Vector3(0f, 12f - CarSpec.RestHeight, 20f) : car.position, Quaternion.Euler(0f, 0f, onTheCeiling ? 180f : 0f));
            view.Snap();
            Watch(4f, () => car.position += car.forward * (3f * Dt));
            for (int i = 0; i < 120; i++)
            {
                car.position += car.forward * (3f * Dt);
                view.Advance(Dt);
                if (angle == CameraView.Driver)
                {
                    Assert.Less(Vector3.Angle(view.transform.forward, car.forward), 1f);
                    continue;
                }
                Vector3 seen = lens.WorldToViewportPoint(car.position);
                Assert.IsTrue(seen.z > 1f && seen.x is > 0.05f and < 0.95f && seen.y is > 0.05f and < 0.95f, $"{angle}: the car is at {seen} in the picture");
                Vector3 toCar = car.position - view.transform.position;
                Assert.IsFalse(Physics.Raycast(view.transform.position, toCar.normalized, toCar.magnitude - 0.5f, Layers.WorldMask), $"{angle}: something hides the car");
            }
        }

        /// <summary>Where a car is so many metres behind a point 12 m in front of a loop: it drives in, all the way round and out again.</summary>
        static (Vector3 position, Quaternion rotation) ThroughTheLoop(float way)
        {
            const float runUp = 12f, round = 2f * Mathf.PI * Level.LoopRadius;
            float share = Mathf.Clamp01((way - runUp) / round), offTheLoop = Mathf.Min(way - runUp, 0f) + Mathf.Max(way - runUp - round, 0f);
            (Vector3 point, Vector3 inward) = Level.OnLoop(LevelLoop.LoopX, LevelLoop.LoopZ, share);
            Quaternion rotation = Quaternion.LookRotation(Level.AlongLoop(share), inward);
            return (point + CarSpec.RestHeight * inward + offTheLoop * (rotation * Vector3.forward), rotation);
        }

        [Test]
        public void TheCameraWatchesTheCarAllTheWayRoundALoop([Values(0f, ViewCamera.ThreeQuarter, 40f)] float fromYaw, [Values(13f, 21f)] float speed)
        {
            arena.Destroy();
            arena = new Arena(new LevelLoop());
            Physics.SyncTransforms();
            view.Loops = arena.Level.Loops;
            view.Show(CameraView.Chase, fromYaw);
            (car.position, car.rotation) = ThroughTheLoop(0f);
            view.Snap();
            for (float way = 0f; way < 75f; way += speed * Dt)
            {
                (car.position, car.rotation) = ThroughTheLoop(way);
                view.Advance(Dt);
                Vector3 toCar = car.position - view.transform.position, seen = lens.WorldToViewportPoint(car.position);
                Assert.IsTrue(seen.z > 0f && seen.x is > 0.05f and < 0.95f && seen.y is > 0.05f and < 0.95f, $"after {way:0.0} m the car is at {seen} in the picture");
                Assert.IsFalse(Physics.Raycast(view.transform.position, toCar.normalized, toCar.magnitude - 0.5f, Layers.WorldMask), $"after {way:0.0} m something hides the car");
                Assert.Greater(toCar.magnitude, 4f, $"after {way:0.0} m the camera is so near that the car fills the picture");
            }
        }

        [Test]
        public void EveryViewCanBeReachedWithOneKeyAndComesRound()
        {
            int views = Enum.GetValues(typeof(CameraView)).Length;
            for (int i = 1; i <= views; i++)
            {
                view.ShowNext();
                Assert.AreEqual((CameraView)(i % views), view.View);
            }
        }

        [Test]
        public void FreeCameraFliesWhereItIsSteeredAndComesBack()
        {
            Vector3 before = view.transform.position;
            view.ToggleFree();
            Assert.AreEqual(before, view.transform.position, "letting go must not make it jump");
            Vector3 ahead = view.transform.forward;
            for (int i = 0; i < 60; i++) view.Steer(new CameraInput { Fly = Vector3.forward }, Dt);
            Assert.Less(Vector3.Distance(before + 14f * ahead, view.transform.position), 0.1f, "14 m/s straight ahead");
            car.position += Vector3.right * 30f;
            Vector3 there = view.transform.position;
            Watch(1f);
            Assert.AreEqual(there, view.transform.position, "it no longer follows the car");
            view.ToggleFree();
            Watch(2f);
            Assert.Less(Vector3.Distance(view.transform.position, car.position), 10f);
        }

        [Test]
        public void TheCameraStaysOnTheCarsSideOfAWall()
        {
            // Just past the wall, looking back at it from ahead would put the camera behind the wall.
            car.SetPositionAndRotation(new Vector3(0f, CarSpec.RestHeight, ProvingGround.WallZ + 3f), Quaternion.identity);
            view.Show(CameraView.Chase);
            view.Snap();
            Assert.Greater(view.transform.position.z, ProvingGround.WallZ + ProvingGround.WallThickness / 2f);
        }
    }
}
