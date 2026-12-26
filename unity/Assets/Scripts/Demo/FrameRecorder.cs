using System;
using System.IO;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Saves what a camera sees as numbered JPG files, one per call. Works without a window (-batchmode), but not
    /// with -nographics. The caller decides when a frame is due, so video time is exact at any computing speed.
    /// </summary>
    public sealed class FrameRecorder : IDisposable
    {
        readonly Camera camera;
        readonly string folder;
        readonly RenderTexture target;
        readonly Texture2D pixels;

        public int Frames { get; private set; }

        public FrameRecorder(Camera camera, string folder, int width = 1280) : this(camera, width)
        {
            this.folder = folder;
            Directory.CreateDirectory(folder);
            foreach (string old in Directory.GetFiles(folder, "?????.jpg")) File.Delete(old);
        }

        FrameRecorder(Camera camera, int width)
        {
            this.camera = camera;
            int height = width * 9 / 16;
            target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB) { antiAliasing = 4 };
            pixels = new Texture2D(width, height, TextureFormat.RGB24, false);
        }

        public void Capture()
        {
            Render();
            File.WriteAllBytes(Path.Combine(folder, $"{Frames++:00000}.jpg"), pixels.EncodeToJPG(95));
        }

        /// <summary>Where a point of the scene is in the pictures, as shares of their width from the left and of their height from the top.</summary>
        public Vector2 Locate(Vector3 point)
        {
            camera.targetTexture = target;      // which gives the camera the shape of the pictures
            Vector3 seen = camera.WorldToViewportPoint(point);
            camera.targetTexture = null;
            return new Vector2(seen.x, 1f - seen.y);
        }

        /// <summary>A single picture, as PNG.</summary>
        public static void Save(Camera camera, string path, int width = 1280)
        {
            using var recorder = new FrameRecorder(camera, width);
            recorder.Render();
            File.WriteAllBytes(path, recorder.pixels.EncodeToPNG());
        }

        void Render()
        {
            camera.targetTexture = target;
            camera.Render();
            RenderTexture previous = RenderTexture.active;
            RenderTexture.active = target;
            pixels.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0, false);
            RenderTexture.active = previous;
            camera.targetTexture = null;
        }

        public void Dispose()
        {
            UnityEngine.Object.Destroy(target);
            UnityEngine.Object.Destroy(pixels);
        }
    }
}
