using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Pictures for judging looks without opening the editor (needs graphics: no -nographics).
    /// The car from all sides: -executeMethod RocketCarRL.Portrait.Take -portraitTo file.png
    /// Every level from the air and the full course's exact layout: -executeMethod RocketCarRL.Portrait.CoursePlan -portraitTo folder
    /// </summary>
    public static class Portrait
    {
        static string Target()
        {
            string[] args = Environment.GetCommandLineArgs();
            return args[Array.IndexOf(args, "-portraitTo") + 1];
        }

        public static void CoursePlan()
        {
            string folder = Target();
            ProjectSetup.Run();
            Levels(Path.Combine(folder, "levels"));
            Layout("Course", Path.Combine(folder, "layout.json"));
        }

        public static void Take()
        {
            string path = Target();
            ProjectSetup.Run();
            EditorSceneManager.OpenScene(ProjectSetup.ScenePath);
            var level = new LevelDrive();
            var materials = AssetDatabase.LoadAssetAtPath<MaterialSet>($"{ProjectSetup.Folder}/Materials.asset");
            _ = new Arena(level, Vector3.zero, materials);
            var car = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>($"{ProjectSetup.Folder}/Car.prefab"));
            car.SetActive(true);
            car.transform.position = Vector3.up * CarSpec.RestHeight;
            GameObject.Find("Goal marker")?.SetActive(false);

            (Vector3 from, float zoom)[] views =
            {
                (new Vector3(4.6f, 1.9f, 5.2f), 30f), (new Vector3(-4.6f, 2f, -5.4f), 30f), (new Vector3(8f, 0.5f, 0f), 30f),
                (new Vector3(0f, 0.75f, 7f), 26f), (new Vector3(0f, 1f, -7f), 26f), (new Vector3(0.01f, 8.5f, 0f), 30f),
            };
            const int w = 960, h = 540;
            var sheet = new Texture2D(3 * w, 2 * h, TextureFormat.RGB24, false);
            var camera = Camera.main;
            var target = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB) { antiAliasing = 8 };
            for (int i = 0; i < views.Length; i++)
            {
                camera.fieldOfView = views[i].zoom;
                camera.transform.position = views[i].from;
                camera.transform.LookAt(Vector3.up * 0.45f);
                camera.targetTexture = target;
                camera.Render();
                RenderTexture.active = target;
                sheet.ReadPixels(new Rect(0, 0, w, h), i % 3 * w, (1 - i / 3) * h);
            }
            File.WriteAllBytes(path, sheet.EncodeToPNG());
            Debug.Log($"Portrait saved to {path}, car body {car.GetComponentInChildren<MeshFilter>().sharedMesh.vertexCount} vertices");
        }

        static void Levels(string folder)
        {
            Directory.CreateDirectory(folder);
            var materials = AssetDatabase.LoadAssetAtPath<MaterialSet>($"{ProjectSetup.Folder}/Materials.asset");
            const int w = 1600, h = 900;
            foreach (string id in Level.Ids)
            {
                EditorSceneManager.OpenScene(ProjectSetup.ScenePath);
                Level level = Level.Create(id);
                var random = Unity.Mathematics.Random.CreateFromIndex(4);
                EpisodeSetup setup = level.Sample(ref random, 1f);
                new Arena(level, Vector3.zero, materials).RestartTraffic(setup.TrafficTime);
                var car = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>($"{ProjectSetup.Folder}/Car.prefab"));
                car.SetActive(true);
                car.transform.SetPositionAndRotation(setup.Position, setup.Rotation);
                var marker = GameObject.Find("Goal marker").GetComponent<GoalMarker>();
                foreach (Goal goal in setup.Goals) UnityEngine.Object.Instantiate(marker).Show(goal);
                marker.gameObject.SetActive(false);

                Camera camera = Camera.main;
                Vector2 half = level.PlatformHalfSize;
                float reach = 1.5f * Mathf.Max(half.x * 1.25f, half.y) + 12f;
                Quaternion view = Quaternion.Euler(34f, -52f, 0f);
                camera.fieldOfView = 45f;
                camera.transform.SetPositionAndRotation(Vector3.up * 2f - view * Vector3.forward * reach, view);
                var target = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB) { antiAliasing = 8 };
                camera.targetTexture = target;
                camera.Render();
                RenderTexture.active = target;
                var picture = new Texture2D(w, h, TextureFormat.RGB24, false);    // opening a scene would destroy a shared one
                picture.ReadPixels(new Rect(0, 0, w, h), 0, 0);
                File.WriteAllBytes(Path.Combine(folder, id + ".png"), picture.EncodeToPNG());
            }
            Debug.Log($"Pictures of {Level.Ids.Length} levels saved to {folder}");
        }

        /// <summary>The exact layout of a level at its hardest as JSON, from which maps are drawn.</summary>
        static void Layout(string id, string path)
        {
            float[] V(Vector3 v) => new[] { v.x, v.y, v.z };
            float[][] Corners(Vector3 centre, Vector3 size, Quaternion rotation) => Enumerable.Range(0, 8).Select(i =>
                V(centre + rotation * Vector3.Scale(size, new Vector3((i & 1) - 0.5f, (i >> 1 & 1) - 0.5f, (i >> 2) - 0.5f)))).ToArray();

            Level level = Level.Create(id);
            var random = Unity.Mathematics.Random.CreateFromIndex(4);
            EpisodeSetup[] setups = Enumerable.Range(0, 400).Select(_ => level.Sample(ref random, 1f)).ToArray();
            File.WriteAllText(path, JsonConvert.SerializeObject(new
            {
                level.Id, level.Title, level.Task, level.TimeLimit,
                HalfSize = new[] { level.PlatformHalfSize.x, level.PlatformHalfSize.y },
                Blocks = level.Blocks(1f).Concat(level.Loops.SelectMany(l => Level.LoopInPieces(l.x, l.y))).Select(b => new { Surface = b.Surface.ToString(), Corners = Corners(b.Centre, b.Size, b.Rotation) }),
                Vehicles = level.Vehicles(1f).Select(v => new
                {
                    Kind = v.Kind.ToString(),
                    Boxes = v.Boxes.Select(b => Corners(v.Start + Quaternion.Euler(0f, v.Heading, 0f) * b.center, b.size, Quaternion.Euler(0f, v.Heading, 0f))),
                }),
                Goals = setups[0].Goals.Select((g, i) => new
                {
                    Kind = g.Kind.ToString(), Point = V(g.Point), Opening = new[] { g.Opening.x, g.Opening.y }, Obstacle = level is LevelCourse ? LevelCourse.Stages[i] : "",
                }),
                Starts = setups.Select(s => V(s.Position)),
            }, Formatting.Indented));
            Debug.Log($"Layout of {level.Id} saved to {path}");
        }
    }
}
