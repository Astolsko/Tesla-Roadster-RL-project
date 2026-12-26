using System.Collections.Generic;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// How a car lies down on its right side in the air and gets up again. The rockets that turn it also push it towards its roof, so it
    /// is thrown sideways by almost 3 m/s. Whoever wants to fly straight while lying on the side has to bring that speed along the other way.
    /// </summary>
    public static class KnifeEdge
    {
        public const float OnSide = Mathf.PI / 2f, FullLiftUpTo = 0.6f;     // rad

        /// <summary>The car at one moment, seen from behind. Angles are positive when the roof goes to the right.</summary>
        public struct Moment { public float Seconds, X, Y, SpeedX, SpeedY, Angle, Rate; }

        /// <summary>
        /// Roll acceleration to the right that turns the car to an angle and stops it there as fast as it can: the hardest push that still
        /// leaves enough room to brake afterwards.
        /// </summary>
        public static float Turn(float angle, float rate, float to, float decisionTime, float strength = 1f)
        {
            float way = Mathf.Sign(to - angle), left = Mathf.Abs(to - angle), towards = way * rate, most = strength * FlightControl.MaxRoll;
            if (left < 0.25f) return Mathf.Clamp(40f * (to - angle) - 10f * rate, -FlightControl.MaxRoll, FlightControl.MaxRoll);
            float hardest = -FlightControl.MaxRoll;
            for (float push = most; push > hardest; push -= 0.1f * FlightControl.MaxRoll)
            {
                float next = towards + push * decisionTime, after = left - decisionTime * (towards + 0.5f * push * decisionTime);
                if (next > 0f && (after < 0.05f || next * next / (2f * after) > 0.85f * FlightControl.MaxRoll)) continue;
                hardest = push;
                break;
            }
            return way * hardest;
        }

        /// <summary>The average thrust, 0 to 1, that the corner rockets give while they turn the car: all they can while it is upright, then as little as possible.</summary>
        public static float Lift(float angle, float turn)
        {
            float share = 0.5f * Mathf.Min(1f, Mathf.Abs(turn) / FlightControl.MaxRoll);
            return Mathf.Abs(angle) < FullLiftUpTo ? 1f - share : share;
        }

        /// <summary>Plays the whole manoeuvre: down on the side, a while like that, and up again. It begins at 0 with the given climb and no sideways speed.</summary>
        public static List<Moment> Play(float climb, float onSide, float strength = 1f, float decisionTime = 0.06f)
        {
            const int substeps = 3;
            float dt = decisionTime / substeps, turn = 0f, down = -1f;
            var now = new Moment { SpeedY = climb };
            var path = new List<Moment> { now };
            for (int i = 0; now.Seconds < 6f; i++)
            {
                if (down < 0f && OnSide - now.Angle < 0.1f && Mathf.Abs(now.Rate) < 1f) down = now.Seconds;
                bool up = down >= 0f && now.Seconds >= down + onSide;
                if (up && now.Angle < 0.1f && Mathf.Abs(now.Rate) < 1f) break;
                if (i % substeps == 0) turn = Turn(now.Angle, now.Rate, up ? 0f : OnSide, decisionTime, strength);
                float push = CarSpec.LiftToWeight * CarSpec.Gravity * Lift(now.Angle, turn);
                now.SpeedX += dt * push * Mathf.Sin(now.Angle);
                now.SpeedY += dt * (push * Mathf.Cos(now.Angle) - CarSpec.Gravity);
                now.Rate += dt * (turn - CarSpec.AngularDamping * now.Rate);
                now.Angle += dt * now.Rate;
                now.X += dt * now.SpeedX;
                now.Y += dt * now.SpeedY;
                now.Seconds += dt;
                path.Add(now);
            }
            return path;
        }

        /// <summary>The moments at which the car has come to lie on its side, and at which it starts to get up.</summary>
        public static (int from, int to) Lying(List<Moment> path, float onSide)
        {
            int from = path.FindIndex(m => OnSide - m.Angle < 0.1f && Mathf.Abs(m.Rate) < 1f);
            int to = path.FindIndex(from, m => m.Seconds >= path[from].Seconds + onSide - 1e-4f);
            return (from, to);
        }
    }
}
