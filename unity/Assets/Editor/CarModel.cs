using UnityEditor;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Puts the car's looks together: the body, four wheels that turn and steer, and a flame for every nozzle.</summary>
    public static class CarModel
    {
        public static CarVisuals Build(Transform car, string folder)
        {
            Material[] body =
            {
                Material(folder, "Car paint", "#a80f1c", 0.88f, metallic: 0.35f),
                Material(folder, "Car glass", "#0b0e13", 0.95f, metallic: 0.3f),
                Material(folder, "Car dark parts", "#17191d", 0.35f),
                Material(folder, "Nozzle", "#8f959e", 0.7f, metallic: 0.9f),
                Material(folder, "Headlight", "#f4f8ff", 0.8f, glow: 1.1f),
                Material(folder, "Taillight", "#ff2a2a", 0.6f, glow: 1.6f),
            };
            Material[] wheel =
            {
                Material(folder, "Tyre", "#141517", 0.2f),
                Material(folder, "Wheel rim", "#7d838c", 0.8f, metallic: 0.9f),
                body[CarBody.Dark],
            };
            Material fire = Material(folder, "Flame", "#ff9a2e", 0f, glow: 2.2f);
            // Bare plastic and rubber: reflecting the sky would turn them grey
            foreach (Material matt in new[] { body[CarBody.Dark], wheel[CarBody.Tyre] })
            {
                matt.EnableKeyword("_GLOSSYREFLECTIONS_OFF");
                matt.SetFloat("_GlossyReflections", 0f);
            }

            var root = new GameObject("Visuals").transform;
            root.SetParent(car, false);
            var visuals = root.gameObject.AddComponent<CarVisuals>();
            visuals.Body = Part(root, "Body", Save(folder, CarBody.Build()), body);

            Mesh front = Save(folder, CarBody.BuildWheel(CarBody.FrontTyreWidth)), rear = Save(folder, CarBody.BuildWheel(CarBody.RearTyreWidth));
            Mesh flame = Save(folder, Flame());
            visuals.Wheels = new Transform[4];
            visuals.Flames = new Transform[4];
            for (int i = 0; i < 4; i++)
            {
                var pivot = new GameObject("Wheel").transform;
                pivot.SetParent(root, false);
                pivot.localPosition = new Vector3(CarSpec.WheelMounts[i].x, CarBody.WheelRest, CarSpec.WheelMounts[i].z);
                // The rim faces outwards on both sides
                Part(pivot, "Tyre and rim", i < 2 ? front : rear, wheel).transform.localRotation = Quaternion.Euler(0f, i % 2 == 0 ? 180f : 0f, 0f);
                visuals.Wheels[i] = pivot;
                visuals.Flames[i] = Nozzle(root, flame, fire, CarBody.CornerNozzle(i), Vector3.down, 0.075f);
            }
            visuals.MainFlame = Nozzle(root, flame, fire, CarBody.MainNozzle + Vector3.back * 0.1f, Vector3.back, 0.13f);
            return visuals;
        }

        static Transform Nozzle(Transform root, Mesh flame, Material fire, Vector3 at, Vector3 direction, float radius)
        {
            var nozzle = new GameObject("Flame").transform;
            nozzle.SetParent(root, false);
            nozzle.localPosition = at;
            nozzle.localRotation = Quaternion.FromToRotation(Vector3.forward, direction);
            MeshRenderer renderer = Part(nozzle, "Fire", flame, fire);
            renderer.transform.localScale = new Vector3(radius, radius, 1f);
            renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            nozzle.gameObject.SetActive(false);
            return nozzle;
        }

        static MeshRenderer Part(Transform parent, string name, Mesh mesh, params Material[] materials)
        {
            var part = new GameObject(name);
            part.transform.SetParent(parent, false);
            part.AddComponent<MeshFilter>().sharedMesh = mesh;
            var renderer = part.AddComponent<MeshRenderer>();
            renderer.sharedMaterials = materials;
            return renderer;
        }

        /// <summary>1 m radius at the nozzle, narrowing to a point 1 m along +z.</summary>
        static Mesh Flame()
        {
            var mesh = new MeshBuilder(1);
            mesh.Turned(0, Vector3.zero, Vector3.forward, 16, true, new Vector2(0.001f, 0f), new Vector2(1f, 0.02f), new Vector2(0.95f, 0.2f), new Vector2(0.62f, 0.55f), new Vector2(0.001f, 1f));
            return mesh.Build("Flame");
        }

        static Mesh Save(string folder, Mesh mesh)
        {
            AssetDatabase.CreateAsset(mesh, $"{folder}/{mesh.name}.mesh");
            return mesh;
        }

        public static Material Material(string folder, string name, string colour, float smoothness, float metallic = 0f, float glow = 0f)
        {
            ColorUtility.TryParseHtmlString(colour, out Color c);
            var material = new Material(Shader.Find("Standard")) { color = c, enableInstancing = true };
            material.SetFloat("_Glossiness", smoothness);
            material.SetFloat("_Metallic", metallic);
            if (glow > 0f)
            {
                material.EnableKeyword("_EMISSION");
                material.globalIlluminationFlags = MaterialGlobalIlluminationFlags.None;
                material.SetColor("_EmissionColor", c.linear * glow);
            }
            AssetDatabase.CreateAsset(material, $"{folder}/{name}.mat");
            return material;
        }
    }
}
