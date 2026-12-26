using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Draws the 24 distance rays of one car: solid as far as something was hit, faint where there is nothing within reach.</summary>
    public sealed class SensorOverlay : MonoBehaviour
    {
        const float Width = 0.035f, Dot = 0.22f;     // m

        LineRenderer[] lines;
        Transform[] dots;

        public static SensorOverlay Create(MaterialSet materials)
        {
            var overlay = new GameObject("Rays").AddComponent<SensorOverlay>();
            overlay.lines = new LineRenderer[SensorRays.Count];
            overlay.dots = new Transform[SensorRays.Count];
            for (int i = 0; i < SensorRays.Count; i++)
            {
                var line = new GameObject($"Ray {i}").AddComponent<LineRenderer>();
                line.transform.SetParent(overlay.transform, false);
                line.sharedMaterial = materials.Ray;
                line.positionCount = 2;
                line.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                line.receiveShadows = false;
                overlay.lines[i] = line;
                GameObject dot = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                DestroyImmediate(dot.GetComponent<Collider>());
                dot.transform.SetParent(overlay.transform, false);
                dot.transform.localScale = Dot * Vector3.one;
                var renderer = dot.GetComponent<Renderer>();
                renderer.sharedMaterial = materials.Goal;
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                overlay.dots[i] = dot.transform;
            }
            return overlay;
        }

        /// <summary>The rays as the car last felt them, from where it is now.</summary>
        public void Show(RocketCarAgent car, SensorRays rays)
        {
            Transform body = car.transform;
            for (int i = 0; i < SensorRays.Count; i++)
            {
                bool hit = rays.Hit(car.Slot, i);
                Vector3 end = body.position + body.rotation * SensorRays.Directions[i] * rays.Distance(car.Slot, i);
                Color colour = hit ? new Color(1f, 0.72f, 0.2f, 0.95f) : new Color(1f, 1f, 1f, 0.16f);
                lines[i].SetPosition(0, body.position);
                lines[i].SetPosition(1, end);
                (lines[i].startColor, lines[i].endColor) = (colour, colour);
                lines[i].widthMultiplier = hit ? Width : 0.5f * Width;
                dots[i].gameObject.SetActive(hit);
                dots[i].position = end;
            }
        }
    }
}
