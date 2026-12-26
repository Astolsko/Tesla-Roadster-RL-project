using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Materials and scenery made by the editor setup script. Referencing them from the scene keeps their shaders in
    /// the build.
    /// </summary>
    public sealed class MaterialSet : ScriptableObject
    {
        public Material Platform, Wall, Ceiling, Pillar, Ramp, Goal, Line, Ray;
        public GameObject ParkedCar, Truck, Bus;     // looks only, standing on the ground at their origin
        public Material[] ParkedPaints, CrowdPaints;

        public const float TileSize = 5f;   // m covered by one repeat of the grid texture

        public void Dress(Renderer renderer, in Block block)
        {
            renderer.sharedMaterial = block.Surface switch
            {
                Surface.Platform => Platform,
                Surface.Wall => Wall,
                Surface.Ceiling => Ceiling,
                Surface.Pillar => Pillar,
                _ => Ramp,
            };
            // Upright boxes show their front face, the others their top or underside.
            bool upright = block.Surface is Surface.Wall or Surface.Pillar;
            float across = upright && block.Size.x < block.Size.z ? block.Size.z : block.Size.x;
            renderer.material.mainTextureScale = new Vector2(across, upright ? block.Size.y : block.Size.z) / TileSize;
        }

        /// <summary>A line on the floor. Nothing collides with it, and no ray sees it.</summary>
        public void Paint(Transform floor, Rect line)
        {
            GameObject paint = GameObject.CreatePrimitive(PrimitiveType.Cube);
            DestroyImmediate(paint.GetComponent<Collider>());
            paint.name = "Line";
            paint.transform.SetParent(floor, false);
            paint.transform.localPosition = new Vector3(line.center.x, 0.004f, line.center.y);
            paint.transform.localScale = new Vector3(line.width, 0.008f, line.height);
            var renderer = paint.GetComponent<Renderer>();
            renderer.sharedMaterial = Line;
            renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        }

        public void Dress(Transform vehicle, in Vehicle kind, int index)
        {
            GameObject looks = Instantiate(kind.Kind switch { VehicleKind.Truck => Truck, VehicleKind.Bus => Bus, _ => ParkedCar }, vehicle, false);
            if (kind.Kind != VehicleKind.ParkedCar) return;
            var body = looks.GetComponentInChildren<MeshRenderer>();
            Material[] parts = body.sharedMaterials;
            parts[0] = ParkedPaints[index % ParkedPaints.Length];
            body.sharedMaterials = parts;
        }
    }
}
