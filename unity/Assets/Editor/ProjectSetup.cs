using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace RocketCarRL
{
    /// <summary>
    /// Generates everything that is not code: layers, physics and player settings, materials, the car prefab and
    /// the scene. Every build runs it, so the scene can never be out of step with the scripts. Nothing under
    /// Assets/Generated is edited by hand or committed.
    /// </summary>
    public static class ProjectSetup
    {
        public const string Folder = "Assets/Generated";
        public const string ScenePath = Folder + "/RocketCar.unity";
        const string Sky = "#cdd9e5";

        [MenuItem("Rocket Car/Generate scene")]
        public static void Run()
        {
            ConfigureProject();
            CopyBundledFiles();
            AssetDatabase.DeleteAsset(Folder);
            AssetDatabase.CreateFolder("Assets", "Generated");
            RocketCarAgent car = CreateCarPrefab();
            MaterialSet materials = CreateMaterials(car);
            CreateScene(car, materials);
            AssetDatabase.SaveAssets();
            Debug.Log($"Generated {ScenePath}");
        }

        static void ConfigureProject()
        {
            var tags = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
            SerializedProperty layers = tags.FindProperty("layers");
            layers.GetArrayElementAtIndex(Layers.World).stringValue = "World";
            layers.GetArrayElementAtIndex(Layers.Car).stringValue = "Car";
            tags.ApplyModifiedPropertiesWithoutUndo();

            Layers.ApplyCollisionMatrix();
            Physics.gravity = Vector3.down * CarSpec.Gravity;
            var physics = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/DynamicsManager.asset")[0]);
            physics.FindProperty("m_EnableEnhancedDeterminism").boolValue = true;
            physics.ApplyModifiedPropertiesWithoutUndo();

            PlayerSettings.companyName = "RocketCarRL";
            PlayerSettings.productName = "Rocket Car";
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Standalone, "local.rocketcarrl.app");
            PlayerSettings.colorSpace = ColorSpace.Linear;
            PlayerSettings.runInBackground = true;      // training must not pause when another window is in front
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.defaultScreenWidth = 1280;
            PlayerSettings.defaultScreenHeight = 720;
            PlayerSettings.resizableWindow = true;
            PlayerSettings.SplashScreen.show = false;

            // Unity's inference package adds this symbol when it builds and removes it when it tests, so the project
            // would look modified after every run. It only reports model imports in the editor, which we never do.
            PlayerSettings.GetScriptingDefineSymbols(NamedBuildTarget.Standalone, out string[] symbols);
            PlayerSettings.SetScriptingDefineSymbols(NamedBuildTarget.Standalone, symbols.Where(s => s != "SENTIS_ANALYTICS_ENABLED").ToArray());
        }

        /// <summary>The app carries copies of the reward weights, of the starts for practice on the course and of the brains chosen for show, so it also works away from the repository.</summary>
        static void CopyBundledFiles()
        {
            string repository = Path.Combine(Application.dataPath, "..", "..");
            Copy(Path.Combine(repository, "configs", "rewards"), Path.Combine(Application.streamingAssetsPath, "rewards"));
            string flights = Path.Combine(repository, "configs", "course_flights.csv");
            if (File.Exists(flights)) File.Copy(flights, Path.Combine(Application.streamingAssetsPath, "course_flights.csv"), true);
            string showcase = Path.Combine(repository, "artifacts", "showcase");
            foreach (string id in Level.Ids) Copy(Path.Combine(showcase, id), Path.Combine(Application.streamingAssetsPath, "brains", id));
            AssetDatabase.Refresh();
        }

        /// <summary>Makes the target hold exactly the files of the source, or nothing if there is no source.</summary>
        static void Copy(string source, string target)
        {
            if (Directory.Exists(target)) foreach (string old in Directory.GetFiles(target)) File.Delete(old);
            if (!Directory.Exists(source)) return;
            Directory.CreateDirectory(target);
            foreach (string file in Directory.GetFiles(source).Where(f => !Path.GetFileName(f).StartsWith(".")))
                File.Copy(file, Path.Combine(target, Path.GetFileName(file)));
        }

        static MaterialSet CreateMaterials(RocketCarAgent car)
        {
            var set = ScriptableObject.CreateInstance<MaterialSet>();
            set.Platform = Tiled("Platform", new Color(0.58f, 0.63f, 0.68f), new Color(0.76f, 0.80f, 0.84f));
            set.Wall = Tiled("Wall", new Color(0.86f, 0.62f, 0.33f), new Color(0.95f, 0.78f, 0.52f));
            set.Ceiling = Tiled("Ceiling", new Color(0.62f, 0.78f, 0.74f, 0.3f), new Color(0.88f, 0.97f, 0.94f, 0.85f));
            SeeThrough(set.Ceiling);    // or it would hide the cars from a camera above it
            set.Goal = CarModel.Material(Folder, "Goal", "#16a37a", 0.2f, glow: 0.8f);
            set.Line = CarModel.Material(Folder, "Line", "#eef2f5", 0.1f);
            set.Ray = new Material(Shader.Find("Sprites/Default")) { name = "Ray" };    // takes its colour from the line it draws, and needs no light
            AssetDatabase.CreateAsset(set.Ray, $"{Folder}/Ray.mat");
            set.Pillar = Tiled("Pillar", new Color(0.30f, 0.44f, 0.63f), new Color(0.52f, 0.66f, 0.84f));
            set.Ramp = Tiled("Ramp", new Color(0.44f, 0.40f, 0.60f), new Color(0.66f, 0.62f, 0.82f));
            // Parked cars stay quiet so that the player's car stands out. A crowd is bright, because grey means failed.
            set.ParkedPaints = Paints("Parked", "#8b939c", "#dfe2e5", "#39404b", "#27415f", "#3c5747", "#777066");
            set.CrowdPaints = Paints("Crowd", "#a80f1c", "#1c58b8", "#0d8a72", "#e08a12", "#6d43b0", "#4d9130", "#c2387e", "#f1f3f5");
            set.ParkedCar = Scenery.ParkedCar(car, Folder);
            set.Truck = Scenery.Truck(Folder);
            set.Bus = Scenery.Bus(Folder);
            AssetDatabase.CreateAsset(set, $"{Folder}/Materials.asset");
            return set;
        }

        static Material[] Paints(string name, params string[] colours) =>
            colours.Select((c, i) => CarModel.Material(Folder, $"{name} paint {i}", c, 0.85f, metallic: 0.3f)).ToArray();

        /// <summary>One tile with a line around it. A plain surface would hide speed and distance.</summary>
        static Material Tiled(string name, Color fill, Color line)
        {
            const int size = 256, border = 3;
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, true)
            {
                wrapMode = TextureWrapMode.Repeat, filterMode = FilterMode.Trilinear, anisoLevel = 16,
            };
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                    texture.SetPixel(x, y, x < border || y < border || x >= size - border || y >= size - border ? line : fill);
            texture.Apply(true);
            AssetDatabase.CreateAsset(texture, $"{Folder}/{name} tile.asset");
            Material material = CarModel.Material(Folder, name, "#ffffff", 0.08f);
            material.mainTexture = texture;
            return material;
        }

        /// <summary>What the inspector does when the Standard shader's rendering mode is set to Fade.</summary>
        static void SeeThrough(Material material)
        {
            material.SetFloat("_Mode", 2f);
            material.SetOverrideTag("RenderType", "Transparent");
            material.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
            material.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
            material.SetFloat("_ZWrite", 0f);
            material.EnableKeyword("_ALPHABLEND_ON");
            material.renderQueue = (int)RenderQueue.Transparent;
        }

        static RocketCarAgent CreateCarPrefab()
        {
            RocketCarAgent car = RocketCarAgent.Build();
            CarModel.Build(car.transform, Folder);
            GameObject prefab = PrefabUtility.SaveAsPrefabAsset(car.gameObject, $"{Folder}/Car.prefab");
            Object.DestroyImmediate(car.gameObject);
            return prefab.GetComponent<RocketCarAgent>();
        }

        static void CreateScene(RocketCarAgent car, MaterialSet materials)
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            ColorUtility.TryParseHtmlString(Sky, out Color sky);
            RenderSettings.skybox = null;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.52f, 0.58f, 0.66f);
            RenderSettings.ambientEquatorColor = new Color(0.47f, 0.50f, 0.55f);
            RenderSettings.ambientGroundColor = new Color(0.50f, 0.51f, 0.53f);
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Linear;
            RenderSettings.fogColor = sky;
            RenderSettings.fogStartDistance = 110f;
            RenderSettings.fogEndDistance = 380f;

            // Something for the paint and glass to reflect
            RenderSettings.defaultReflectionMode = DefaultReflectionMode.Custom;
            RenderSettings.customReflectionTexture = CreateReflections(sky);

            var sun = new GameObject("Sun").AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.transform.rotation = Quaternion.Euler(52f, -35f, 0f);
            sun.color = new Color(1f, 0.97f, 0.91f);
            sun.intensity = 1f;
            sun.shadows = LightShadows.Soft;
            sun.shadowStrength = 0.65f;

            var camera = new GameObject("Camera") { tag = "MainCamera" }.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = sky;
            camera.fieldOfView = 55f;
            camera.nearClipPlane = 0.1f;
            camera.farClipPlane = 400f;
            var view = camera.gameObject.AddComponent<ViewCamera>();

            var root = new GameObject("Rocket car");
            var simulation = root.AddComponent<Simulation>();
            simulation.CarPrefab = car;
            simulation.Materials = materials;
            simulation.GoalMarker = CreateGoalMarker(materials.Goal);
            var play = root.AddComponent<PlaySession>();
            play.Simulation = simulation;
            play.Camera = view;
            var bootstrap = root.AddComponent<Bootstrap>();
            bootstrap.Simulation = simulation;
            bootstrap.Play = play;
            bootstrap.Camera = view;
            EditorSceneManager.SaveScene(scene, ScenePath);
        }

        /// <summary>A plain studio sky: bright at the horizon, blue overhead, grey ground, and two long soft lights.</summary>
        static Cubemap CreateReflections(Color horizon)
        {
            const int size = 128;
            var map = new Cubemap(size, TextureFormat.RGBAHalf, true) { name = "Reflections" };
            Color zenith = new(0.36f, 0.5f, 0.7f), ground = new(0.3f, 0.32f, 0.34f), lamp = new(1.9f, 1.85f, 1.75f);
            for (int face = 0; face < 6; face++)
            {
                for (int y = 0; y < size; y++)
                    for (int x = 0; x < size; x++)
                    {
                        float u = 2f * (x + 0.5f) / size - 1f, v = 1f - 2f * (y + 0.5f) / size;
                        Vector3 d = ((CubemapFace)face switch
                        {
                            CubemapFace.PositiveX => new Vector3(1f, v, -u), CubemapFace.NegativeX => new Vector3(-1f, v, u),
                            CubemapFace.PositiveY => new Vector3(u, 1f, -v), CubemapFace.NegativeY => new Vector3(u, -1f, v),
                            CubemapFace.PositiveZ => new Vector3(u, v, 1f), _ => new Vector3(-u, v, -1f),
                        }).normalized;
                        Color c = d.y > 0f ? Color.Lerp(horizon, zenith, Mathf.Sqrt(d.y)) : Color.Lerp(horizon * 0.8f, ground, Mathf.Clamp01(-6f * d.y));
                        float elevation = Mathf.Asin(d.y) * Mathf.Rad2Deg;
                        float strip = Mathf.SmoothStep(0f, 1f, 1f - Mathf.Abs(elevation - 48f) / 11f) * Mathf.Clamp01(3f * Mathf.Abs(d.x) - 0.6f);
                        map.SetPixel((CubemapFace)face, x, y, Color.Lerp(c, lamp, strip).linear);
                    }
            }
            map.Apply(true);
            map.SmoothEdges();
            AssetDatabase.CreateAsset(map, $"{Folder}/Reflections.asset");
            return map;
        }

        static GoalMarker CreateGoalMarker(Material material)
        {
            var marker = new GameObject("Goal marker").AddComponent<GoalMarker>();
            marker.Ring = CreateRing(marker.transform, material);
            marker.Pole = Cube(marker.transform, material, Vector3.zero, new Vector3(0.07f, GoalMarker.PoleHeight, 0.07f), Quaternion.identity);
            marker.Frame = new Transform[4];
            for (int i = 0; i < 4; i++) marker.Frame[i] = Cube(marker.transform, material, Vector3.zero, Vector3.one, Quaternion.identity);
            return marker;
        }

        /// <summary>A ring exactly as wide as the area that counts as "on the goal".</summary>
        static Transform CreateRing(Transform parent, Material material)
        {
            var marker = new GameObject("Ring").transform;
            marker.SetParent(parent, false);
            const int segments = 48;
            const float width = 0.16f;
            float radius = Episode.GoalRadius - width / 2f, length = 2f * Mathf.PI * radius / segments * 1.05f;
            for (int i = 0; i < segments; i++)
            {
                Quaternion turn = Quaternion.Euler(0f, 360f * i / segments, 0f);
                Cube(marker, material, turn * Vector3.forward * radius + Vector3.up * 0.015f, new Vector3(length, 0.03f, width), turn);
            }
            return marker;
        }

        static Transform Cube(Transform parent, Material material, Vector3 at, Vector3 size, Quaternion rotation)
        {
            GameObject cube = GameObject.CreatePrimitive(PrimitiveType.Cube);
            Object.DestroyImmediate(cube.GetComponent<Collider>());
            cube.transform.SetParent(parent, false);
            cube.transform.localPosition = at;
            cube.transform.localRotation = rotation;
            cube.transform.localScale = size;
            var renderer = cube.GetComponent<MeshRenderer>();
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            return cube.transform;
        }
    }
}
