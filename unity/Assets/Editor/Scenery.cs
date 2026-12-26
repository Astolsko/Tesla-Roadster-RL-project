using UnityEditor;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Looks of the vehicles that are obstacles. All stand on the ground at their origin with their front towards +z.</summary>
    public static class Scenery
    {
        const int Paint = 0, Glass = 1, Dark = 2, Headlight = 3, Taillight = 4, Materials = 5;

        /// <summary>The player's car without engine, flames or moving parts.</summary>
        public static GameObject ParkedCar(RocketCarAgent car, string folder)
        {
            var root = new GameObject("Parked car");
            GameObject looks = Object.Instantiate(car.GetComponentInChildren<CarVisuals>(true).gameObject, root.transform, false);
            looks.transform.localPosition = Vector3.up * CarSpec.RestHeight;
            var visuals = looks.GetComponent<CarVisuals>();
            foreach (Transform flame in visuals.Flames) Object.DestroyImmediate(flame.gameObject);
            Object.DestroyImmediate(visuals.MainFlame.gameObject);
            Object.DestroyImmediate(visuals);
            return Save(root, folder);
        }

        public static GameObject Truck(string folder)
        {
            var mesh = new MeshBuilder(Materials);
            mesh.Box(Paint, new Vector3(0f, 2.2f, -1.2f), new Vector3(2.5f, 2.6f, 7.6f));                      // load
            mesh.Box(Dark, new Vector3(0f, 0.7f, -0.2f), new Vector3(1.1f, 0.4f, 9.2f));                       // frame
            mesh.Box(Paint, new Vector3(0f, 1.05f, 3.8f), new Vector3(2.4f, 1.1f, 2.4f));                      // cab
            mesh.Box(Paint, new Vector3(0f, 2.23f, 3.6f), new Vector3(2.4f, 1.26f, 2f), default, 0.94f, 0.86f);
            mesh.Box(Glass, new Vector3(0f, 2.2f, 4.62f), new Vector3(2.04f, 0.8f, 0.06f));
            foreach (float side in new[] { -1f, 1f }) mesh.Box(Glass, new Vector3(1.17f * side, 2.2f, 3.8f), new Vector3(0.05f, 0.62f, 1.05f));
            Lights(mesh, 0.95f, 0.85f, 5.01f, 1.05f, -5.01f, 1.05f);
            foreach (float z in new[] { 3.7f, -2.7f, -3.9f }) Axle(mesh, z);
            return Finish(mesh, "Truck", "#c9861f", folder);
        }

        public static GameObject Bus(string folder)
        {
            var mesh = new MeshBuilder(Materials);
            mesh.Box(Paint, new Vector3(0f, 1.8f, 0f), new Vector3(2.5f, 2.8f, 11f));
            mesh.Box(Dark, new Vector3(0f, 0.5f, 0f), new Vector3(2.2f, 0.4f, 10.4f));
            mesh.Box(Glass, new Vector3(0f, 2.15f, 5.5f), new Vector3(2.2f, 1.3f, 0.06f));
            mesh.Box(Glass, new Vector3(0f, 2.35f, -5.5f), new Vector3(2f, 0.8f, 0.06f));
            foreach (float side in new[] { -1f, 1f })
                for (int i = 0; i < 7; i++) mesh.Box(Glass, new Vector3(1.25f * side, 2.3f, -4.35f + 1.45f * i), new Vector3(0.05f, 0.95f, 1.25f));
            Lights(mesh, 0.98f, 0.98f, 5.51f, 0.85f, -5.51f, 1f);
            foreach (float z in new[] { 3.6f, -3.3f }) Axle(mesh, z);
            return Finish(mesh, "Bus", "#2f7f8f", folder);
        }

        static void Lights(MeshBuilder mesh, float x, float rearX, float front, float frontHeight, float rear, float rearHeight)
        {
            foreach (float side in new[] { -1f, 1f })
            {
                mesh.Box(Headlight, new Vector3(x * side, frontHeight, front), new Vector3(0.34f, 0.2f, 0.05f));
                mesh.Box(Taillight, new Vector3(rearX * side, rearHeight, rear), new Vector3(0.2f, 0.3f, 0.05f));
            }
        }

        static void Axle(MeshBuilder mesh, float z)
        {
            const float radius = 0.5f, width = 0.34f;
            foreach (float side in new[] { -1f, 1f })
                mesh.Turned(Dark, new Vector3(1.05f * side, radius, z), Vector3.right, 28, false, new Vector2(0.001f, -width / 2f), new Vector2(0.92f * radius, -width / 2f),
                    new Vector2(radius, -0.35f * width), new Vector2(radius, 0.35f * width), new Vector2(0.92f * radius, width / 2f), new Vector2(0.001f, width / 2f));
        }

        static GameObject Finish(MeshBuilder mesh, string name, string paint, string folder)
        {
            Mesh built = mesh.Build(name);
            AssetDatabase.CreateAsset(built, $"{folder}/{name}.mesh");
            var root = new GameObject(name);
            var part = new GameObject("Body");
            part.transform.SetParent(root.transform, false);
            part.AddComponent<MeshFilter>().sharedMesh = built;
            Material Existing(string material) => AssetDatabase.LoadAssetAtPath<Material>($"{folder}/{material}.mat");
            part.AddComponent<MeshRenderer>().sharedMaterials = new[]
            {
                CarModel.Material(folder, $"{name} paint", paint, 0.55f), Existing("Car glass"), Existing("Car dark parts"), Existing("Headlight"), Existing("Taillight"),
            };
            return Save(root, folder);
        }

        static GameObject Save(GameObject root, string folder)
        {
            GameObject prefab = PrefabUtility.SaveAsPrefabAsset(root, $"{folder}/{root.name}.prefab");
            Object.DestroyImmediate(root);
            return prefab;
        }
    }
}
