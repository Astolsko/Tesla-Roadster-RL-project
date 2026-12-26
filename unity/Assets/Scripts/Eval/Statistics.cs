using UnityEngine;

namespace RocketCarRL
{
    public static class Statistics
    {
        /// <summary>95% Wilson interval for a success rate over n attempts.</summary>
        public static (float low, float high) Wilson(float rate, int n)
        {
            const float z = 1.96f;
            float d = 1f + z * z / n, centre = (rate + z * z / (2f * n)) / d;
            float half = z * Mathf.Sqrt(rate * (1f - rate) / n + z * z / (4f * n * n)) / d;
            return (Mathf.Max(0f, centre - half), Mathf.Min(1f, centre + half));
        }
    }
}
