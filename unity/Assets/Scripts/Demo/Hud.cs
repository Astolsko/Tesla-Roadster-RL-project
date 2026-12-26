using System;
using System.Collections.Generic;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Draws text panels and gauges with immediate-mode GUI. Sizes are for a 720-point-high window and scale with it.</summary>
    public sealed class Hud
    {
        static readonly Color Panel = new(0.03f, 0.04f, 0.06f, 0.88f), Track = new(1f, 1f, 1f, 0.16f);
        static readonly Color Thrust = new(1f, 0.62f, 0.2f), Contact = new(0.35f, 0.85f, 0.6f), Goal = new(0.2f, 0.85f, 0.6f);
        static readonly Color Selected = new(0.2f, 0.85f, 0.6f, 0.28f), Lost = new(0.62f, 0.65f, 0.7f);
        const float Margin = 16f, Padding = 12f;

        readonly GUIStyle text = new() { normal = { textColor = Color.white }, wordWrap = true, richText = false };
        float scale, width;

        /// <summary>Call first in every repaint.</summary>
        public void Begin()
        {
            scale = Screen.height / 720f;
            width = Screen.width / scale;
        }

        Rect Scaled(float x, float y, float w, float h) => new(x * scale, y * scale, w * scale, h * scale);

        void Box(float x, float y, float w, float h, Color color, float radius = 0f) =>
            GUI.DrawTexture(Scaled(x, y, w, h), Texture2D.whiteTexture, ScaleMode.StretchToFill, true, 0f, color, 0f, radius * scale);

        void Label(float x, float y, float w, float h, string content, float size, FontStyle style = FontStyle.Normal, TextAnchor anchor = TextAnchor.UpperLeft)
        {
            text.fontSize = Mathf.RoundToInt(size * scale);
            text.fontStyle = style;
            text.alignment = anchor;
            GUI.Label(Scaled(x, y, w, h), content, text);
        }

        public void Title(string title, string detail)
        {
            const float w = 420f, inside = w - 2f * Padding - 40f;    // the arrow needs the right end
            text.fontSize = Mathf.RoundToInt(13f * scale);
            text.fontStyle = FontStyle.Normal;
            float lines = text.CalcHeight(new GUIContent(detail), inside * scale) / scale;
            Box(Margin, Margin, w, 34f + lines + Padding, Panel, 8f);
            Label(Margin + Padding, Margin + 9f, inside, 24f, title, 17f, FontStyle.Bold);
            Label(Margin + Padding, Margin + 34f, inside, lines + 4f, detail, 13f);
        }

        /// <summary>An arrow in the title panel. The bearing is in degrees, clockwise from straight ahead.</summary>
        public void Pointer(float bearing)
        {
            const float x = Margin + 392f, y = Margin + 30f, half = 17f;
            Matrix4x4 upright = GUI.matrix;
            foreach (float barb in new[] { 0f, 40f, -40f })   // the shaft, then two short strokes from its tip
            {
                GUI.matrix = upright;
                GUIUtility.RotateAroundPivot(barb, new Vector2(x, y - half) * scale);
                GUIUtility.RotateAroundPivot(bearing, new Vector2(x, y) * scale);
                Box(x - 2.5f, y - half, 5f, barb == 0f ? 2f * half : 15f, Goal, 2f);
            }
            GUI.matrix = upright;
        }

        public void Help(string help)
        {
            const float w = 250f, line = 17f, keys = 62f;
            string[] lines = help.Split('\n');
            float h = lines.Length * line + 2f * Padding, top = 720f - Margin - h;
            Box(Margin, top, w, h, Panel, 8f);
            for (int i = 0; i < lines.Length; i++)
            {
                string[] parts = lines[i].Split('\t');
                float y = top + Padding + i * line;
                Label(Margin + Padding, y, keys, line, parts[0], 13f, FontStyle.Bold);
                if (parts.Length > 1) Label(Margin + Padding + keys, y, w - keys, line, parts[1], 13f);
            }
        }

        // ---- the list of levels

        const float MenuWidth = 176f, MenuLine = 21f, MenuHeader = 22f;
        int menuEntries;

        /// <summary>A list to click on, at the top right.</summary>
        public void Menu(string[] entries, int current)
        {
            menuEntries = entries.Length;
            float left = width - Margin - MenuWidth;
            Box(left, Margin, MenuWidth, MenuHeader + entries.Length * MenuLine + Padding + 8f, Panel, 8f);
            Label(left + Padding, Margin + 8f, MenuWidth, MenuHeader, "Click a level, or press", 12f);
            for (int i = 0; i < entries.Length; i++)
            {
                float y = Margin + 8f + MenuHeader + i * MenuLine;
                string[] parts = entries[i].Split('\t');
                if (i == current) Box(left + 6f, y - 1f, MenuWidth - 12f, MenuLine - 1f, Selected, 4f);
                Label(left + Padding, y + 1f, 20f, MenuLine, parts[0], 13f, FontStyle.Bold);
                Label(left + Padding + 22f, y + 1f, MenuWidth - 40f, MenuLine, parts[1], 13f);
            }
        }

        /// <summary>Which entry of the list is at this mouse position, if any.</summary>
        public int? MenuAt(Vector3 mouse)
        {
            float x = mouse.x / scale, y = 720f - mouse.y / scale;    // the mouse is measured from the bottom
            int entry = Mathf.FloorToInt((y - Margin - 8f - MenuHeader) / MenuLine);
            return x >= width - Margin - MenuWidth && x <= width - Margin && entry >= 0 && entry < menuEntries ? entry : null;
        }

        // ---- many cars

        /// <summary>How the current wave is doing, and how often the last few made it.</summary>
        public void CrowdStats(Crowd crowd, int cars, IReadOnlyList<(string name, int goal)> obstacles)
        {
            const float w = 292f, line = 19f;
            int rows = obstacles.Count;
            float h = 112f + (rows > 0 ? rows * line + 10f : 0f), left = width - Margin - w, top = 720f - Margin - h, inside = w - 2f * Padding;
            Box(left, top, w, h, Panel, 8f);
            Label(left + Padding, top + 9f, inside, 28f, $"{crowd.Reached} of {cars} made it", 20f, FontStyle.Bold);
            Label(left + Padding, top + 37f, inside, 20f, $"wave {crowd.Wave}: {crowd.Failed} failed, {cars - crowd.Reached - crowd.Failed} on their way", 13f);

            float x = left + Padding, y = top + 60f;
            Box(x, y, inside, 8f, Track, 2f);
            Box(x, y, inside * crowd.Reached / cars, 8f, Contact, 2f);
            Box(x + inside * crowd.Reached / cars, y, inside * crowd.Failed / cars, 8f, Lost, 2f);
            string rate = "The success rate appears after the first wave";
            if (crowd.Rate is { } share)
            {
                (float low, float high) = Statistics.Wilson(share, crowd.RatedCars);
                rate = $"{100f * share:0}% of the last {crowd.RatedCars} cars made it\n(95% interval {100f * low:0} to {100f * high:0}%)";
            }
            Label(x, top + 73f, inside, 36f, rate, 13f);

            for (int i = 0; i < rows; i++)
            {
                float at = top + 114f + i * line;
                int past = crowd.Passed[obstacles[i].goal];
                Label(x, at, 80f, line, obstacles[i].name, 13f);
                Box(x + 82f, at + 4f, inside - 112f, 9f, Track, 2f);
                Box(x + 82f, at + 4f, (inside - 112f) * past / cars, 9f, Contact, 2f);
                Label(x + inside - 26f, at, 26f, line, past.ToString(), 13f, FontStyle.Normal, TextAnchor.UpperRight);
            }
        }

        public void Message(string message)
        {
            const float w = 520f;
            float h = 22f * (message.Split('\n').Length + 1);
            Box((width - w) / 2f, 128f, w, h, Panel, 8f);
            Label((width - w) / 2f, 128f, w, h, message, 17f, FontStyle.Bold, TextAnchor.MiddleCenter);
        }

        const float GaugesWidth = 270f, GaugesHeight = 168f;

        /// <summary>Speed and height, and the car from above: a bar per thruster and a light per wheel on the ground.</summary>
        public void Instruments(RocketCar car, KeyboardDriver keyboard, bool byHand)
        {
            const float w = GaugesWidth, h = GaugesHeight;
            float left = width - Margin - w, top = 720f - Margin - h;
            CarState s = car.State;
            Box(left, top, w, h, Panel, 8f);
            float roll = Mathf.Atan2(s.Right.y, s.Up.y) * Mathf.Rad2Deg;
            Label(left + Padding, top + Padding, 120f, 40f, $"{s.Velocity.magnitude:0.0} m/s", 22f, FontStyle.Bold);
            Label(left + Padding, top + 46f, 130f, 60f, $"height {Mathf.Max(0f, s.Position.y - CarSpec.RestHeight):0.0} m\nroll {roll:0}°\nwheels down {s.WheelsTouching}", 13f);
            if (byHand)
                Label(left + Padding, top + 116f, 130f, 40f, $"assist {(keyboard.Assist ? "on" : "off")}\nhold height {(keyboard.HoverHold ? "on" : "off")}", 13f);

            float cx = left + 200f, cy = top + 76f;
            Box(cx - 20f, cy - 40f, 40f, 80f, Track, 6f);
            for (int i = 0; i < 4; i++)
            {
                float side = i % 2 == 0 ? -1f : 1f, end = i < 2 ? -1f : 1f;
                Bar(cx + side * 36f - 5f, cy + end * 36f - 26f, 10f, 52f, car.Command.Corner(i));
                Box(cx + side * 14f - 4f, cy + end * 26f - 7f, 8f, 14f, car.Wheels[i].Touching ? Contact : Track, 2f);
            }
            Bar(cx - 5f, cy + 46f, 10f, 34f, car.Command.Main);
        }

        /// <summary>All 89 numbers that the brain sees and the 8 that it answers, each as a bar from -1 (down) to 1 (up).</summary>
        public void Senses(ReadOnlySpan<float> seen, in CarCommand answer)
        {
            const float step = 5.7f, bar = 4.4f, gap = 6f, half = 26f, label = 15f, wide = 16f, apart = 33f;
            string[] names = { "throttle", "steer", "front l", "front r", "rear l", "rear r", "main", "yaw" };
            text.fontSize = Mathf.RoundToInt(10f * scale);
            text.fontStyle = FontStyle.Normal;
            blockWidths ??= new float[Observations.Blocks.Length];
            float inside = -gap;
            for (int b = 0; b < blockWidths.Length; b++)       // a block of three numbers is narrower than its name
            {
                (_, int count, string name) = Observations.Blocks[b];
                blockWidths[b] = Mathf.Max(count * step, text.CalcSize(new GUIContent(name)).x / scale);
                inside += blockWidths[b] + gap;
            }
            float w = inside + names.Length * apart + 4f * Padding, h = 2f * half + 2f * label + 2f * Padding;
            bool besideTheGauges = w + 3f * Margin + GaugesWidth <= width;
            float x = Margin, y = 720f - Margin - h - (besideTheGauges ? 0f : GaugesHeight + 10f);
            Box(x, y, w, h, Panel, 8f);
            float at = x + Padding, middle = y + Padding + label + half;
            Label(at, y + 6f, inside, label, "What it sees: 89 numbers from -1 to 1", 12f, FontStyle.Bold);
            for (int b = 0; b < blockWidths.Length; b++)
            {
                (int first, int count, string name) = Observations.Blocks[b];
                Box(at, middle - 0.5f, count * step - (step - bar), 1f, Track);
                for (int i = 0; i < count; i++) Signed(at + i * step, middle, bar, half, seen[first + i], Contact);
                Label(at, middle + half + 2f, blockWidths[b] + 4f, label, name, 10f);
                at += blockWidths[b] + gap;
            }
            at += 2f * Padding - gap;
            Label(at, y + 6f, names.Length * apart, label, "What it does", 12f, FontStyle.Bold);
            float[] values = { answer.Throttle, answer.Steer, answer.FrontLeft, answer.FrontRight, answer.RearLeft, answer.RearRight, answer.Main, answer.Yaw };
            for (int i = 0; i < names.Length; i++)
            {
                Box(at, middle - 0.5f, wide, 1f, Track);
                Signed(at, middle, wide, half, values[i], Thrust);
                Label(at - (apart + 8f - wide) / 2f, middle + half + 2f, apart + 8f, label, names[i], 9f, FontStyle.Normal, TextAnchor.UpperCenter);
                at += apart;
            }
        }

        float[] blockWidths;

        void Signed(float x, float middle, float w, float half, float value, Color colour)
        {
            float tall = Mathf.Max(1f, Mathf.Abs(value) * half);
            Box(x, value >= 0f ? middle - tall : middle, w, tall, colour);
        }

        void Bar(float x, float y, float w, float h, float fill)
        {
            Box(x, y, w, h, Track, 2f);
            if (fill > 0.01f) Box(x, y + h * (1f - fill), w, h * fill, Thrust, 2f);
        }
    }
}
