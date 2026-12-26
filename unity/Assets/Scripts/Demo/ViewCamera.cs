using System;
using UnityEngine;

namespace RocketCarRL
{
    public enum CameraView { Chase, Side, Front, Above, Trackside, Driver }

    /// <summary>What a person did with the camera since the last frame.</summary>
    public struct CameraInput
    {
        public Vector2 Drag;    // share of the window's height; right and up are positive
        public float Zoom;      // notches of the scroll wheel; positive moves closer
        public Vector3 Fly;     // free camera only: right, up, forward, each -1 to 1
        public bool Fast;
    }

    /// <summary>
    /// Looks at a car, or at a fixed point, from any side. Dragging swings the camera round, scrolling moves it closer,
    /// and there are ready-made views to switch between. Free, it flies wherever it is steered.
    /// The horizon stays level while the car rolls, and the camera drops below a car that is upside down, so it can look
    /// along a ceiling instead of hiding behind it. In a loop the track would hide the car from behind, so there it swings round to its side.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    public sealed class ViewCamera : MonoBehaviour
    {
        public const float ThreeQuarter = -32f;    // degrees round from behind; shows height and roll better than straight behind
        public const float PlainFov = 55f;         // degrees, from the bottom of the picture to its top

        static readonly Vector3 BonnetCamera = new(0f, 0.58f, 0.8f);    // from the seat, the bonnet would fill the picture
        const float DegreesPerWindow = 180f;       // for a drag over the window's full height
        const float Nearest = 3f, Farthest = 160f, FlySpeed = 14f;                       // m, m/s
        const float PositionTime = 0.1f, HeadingTime = 0.35f, FlipTime = 0.45f, AsideTime = 0.25f;       // s
        const float Clearance = 0.3f, DriverFov = 72f;                                   // m, degrees

        /// <summary>The level's loops, as in Level.Loops.</summary>
        public Vector2[] Loops = Array.Empty<Vector2>();
        public Transform Target { get; private set; }
        public CameraView View { get; private set; }
        public bool Free { get; private set; }

        float yaw, pitch, distance;                // round the car: from straight behind, above the horizon, away from it
        float freeYaw, freePitch;
        Vector3 anchor, focus, heading = Vector3.forward, stand;
        float upsideDown;                          // 0 upright to 1 on its roof
        float aside;                               // 0 where the camera is wanted to 1 beside a car in a loop

        static (float yaw, float pitch, float distance) Preset(CameraView view) => view switch
        {
            CameraView.Chase => (0f, 16f, 7.5f),
            CameraView.Side => (-90f, 8f, 8f),
            CameraView.Front => (155f, 12f, 7.5f),
            CameraView.Above => (0f, 78f, 22f),
            CameraView.Trackside => (0f, 0f, 13f),
            _ => (0f, 0f, 8f),
        };

        /// <summary>Follows a car. Jumps there at once unless told to glide.</summary>
        public void Follow(Transform target, bool glide = false)
        {
            Target = target;
            if (!glide) Snap();
        }

        /// <summary>Circles a fixed point instead of a car, for watching many cars at once.</summary>
        public void Overlook(Vector3 point, float fromYaw, float fromPitch, float fromDistance)
        {
            Target = null;
            anchor = point;
            heading = Vector3.forward;
            Show(CameraView.Chase);
            (yaw, pitch, distance) = (fromYaw, fromPitch, fromDistance);
            Snap();
        }

        /// <summary>
        /// Looks down on a whole platform, from as near as possible with all of it in the picture and room for text at the top. A long one is
        /// seen from its side: there it fills the picture, and what flies over it shows against the ground.
        /// </summary>
        public void Overlook(Vector3 centre, Vector2 half)
        {
            bool fromTheSide = half.y > 1.4f * half.x;
            float fromYaw = fromTheSide ? -66f : -38f, fromPitch = fromTheSide ? 30f : 36f;
            // Without a window the shape of the picture is only known when it is drawn.
            float high = Mathf.Tan(0.5f * PlainFov * Mathf.Deg2Rad), wide = high * (Application.isBatchMode ? 16f / 9f : GetComponent<Camera>().aspect);
            Vector3 away = Vector3.Scale(Quaternion.Euler(0f, fromYaw, 0f) * Vector3.forward, new Vector3(half.x, 0f, half.y));
            for (float far = 10f; ; far *= 1.03f)
                for (float shift = 0f; shift <= 0.5f; shift += 0.05f)      // aim nearer than the middle: the near half looks larger
                {
                    Overlook(centre - away * shift, fromYaw, fromPitch, far);
                    bool all = true;
                    for (int i = 0; i < 4; i++)
                    {
                        Vector3 corner = transform.InverseTransformPoint(centre + new Vector3((i & 1) == 0 ? half.x : -half.x, 0f, i < 2 ? half.y : -half.y));
                        all &= corner.z > 0f && Mathf.Abs(corner.x) < 0.97f * wide * corner.z && corner.y > -0.92f * high * corner.z && corner.y < 0.72f * high * corner.z;
                    }
                    if (all || far > Farthest) return;
                }
        }

        public void Show(CameraView view, float? fromYaw = null)
        {
            View = view;
            Free = false;
            (yaw, pitch, distance) = Preset(view);
            if (fromYaw.HasValue) yaw = fromYaw.Value;
            stand = Vector3.positiveInfinity;
        }

        public void ShowNext() => Show((CameraView)(((int)View + 1) % Enum.GetValues(typeof(CameraView)).Length));

        /// <summary>Lets go of the car, staying where the camera is, or returns to it.</summary>
        public void ToggleFree()
        {
            Free = !Free;
            Vector3 angles = transform.eulerAngles;
            (freeYaw, freePitch) = (angles.y, Mathf.DeltaAngle(0f, angles.x));
        }

        /// <summary>Jumps straight to the target, for a new start.</summary>
        public void Snap()
        {
            focus = Target != null ? Target.position : anchor;
            stand = Vector3.positiveInfinity;
            upsideDown = aside = 0f;
            if (Target != null)
            {
                Vector3 level = Vector3.ProjectOnPlane(Target.forward, Vector3.up);
                if (level.sqrMagnitude > 0.05f) heading = level.normalized;
            }
            if (!Free) Place();
        }

        public void Steer(in CameraInput input, float dt)
        {
            float turn = input.Drag.x * DegreesPerWindow, tilt = -input.Drag.y * DegreesPerWindow;
            if (Free)
            {
                freeYaw += turn;
                freePitch = Mathf.Clamp(freePitch + tilt, -89f, 89f);
                Quaternion look = Quaternion.Euler(freePitch, freeYaw, 0f);
                Vector3 step = look * new Vector3(input.Fly.x, 0f, input.Fly.z) + Vector3.up * input.Fly.y;
                transform.position += Vector3.ClampMagnitude(step, 1f) * (FlySpeed * (input.Fast ? 4f : 1f) * dt)
                    + look * Vector3.forward * (2f * input.Zoom);
                transform.rotation = look;
                return;
            }
            yaw = Mathf.Repeat(yaw + turn + 180f, 360f) - 180f;
            pitch = Mathf.Clamp(pitch + tilt, View == CameraView.Driver ? -60f : -25f, 88f);
            distance = Mathf.Clamp(distance * Mathf.Exp(-0.12f * input.Zoom), Nearest, Farthest);
        }

        /// <summary>Call once per picture, after the cars have moved.</summary>
        public void Advance(float dt)
        {
            if (Free) return;
            if (Target != null)
            {
                focus = Vector3.Lerp(focus, Target.position, 1f - Mathf.Exp(-dt / PositionTime));
                Vector3 level = Vector3.ProjectOnPlane(Target.forward, Vector3.up);
                bool looping = Array.Exists(Loops, loop => Level.IsRound(loop, Target.position));
                aside = Mathf.Lerp(aside, looping ? 1f : 0f, 1f - Mathf.Exp(-dt / AsideTime));
                if (level.sqrMagnitude > 0.05f && !looping)     // a car leaves a loop the way it came, so the camera need not turn round with it
                    heading = Vector3.Slerp(heading, level.normalized, 1f - Mathf.Exp(-dt / HeadingTime)).normalized;
                upsideDown = Mathf.Lerp(upsideDown, Target.up.y > 0f ? 0f : 1f, 1f - Mathf.Exp(-dt / FlipTime));
            }
            Place();
        }

        void Place()
        {
            var lens = GetComponent<Camera>();
            if (View == CameraView.Driver && Target != null)
            {
                lens.fieldOfView = Mathf.Clamp(DriverFov * distance / Preset(CameraView.Driver).distance, 25f, 100f);
                transform.SetPositionAndRotation(Target.TransformPoint(BonnetCamera), Target.rotation * Quaternion.Euler(pitch, yaw, 0f));
                return;
            }
            if (View == CameraView.Trackside)
            {
                // Stands beside the track a little way ahead, turns to follow, and moves on when the car has gone by or behind something.
                Quaternion round = Quaternion.LookRotation(heading) * Quaternion.Euler(0f, yaw, 0f);
                if (!(Vector3.Distance(stand, focus) < 38f) || Physics.Linecast(stand, focus, Layers.WorldMask)) stand = Clear(focus, round * new Vector3(9f, 0f, 14f) + Vector3.up * 2.6f);
                lens.fieldOfView = Mathf.Clamp(PlainFov * distance / Preset(CameraView.Trackside).distance, 8f, 90f);
                transform.SetPositionAndRotation(stand, Quaternion.LookRotation(focus + Vector3.up * 0.3f - stand));
                return;
            }
            lens.fieldOfView = PlainFov;
            Vector3 view = Quaternion.LookRotation(heading) * Quaternion.Euler(Mathf.Lerp(pitch, -0.6f * pitch, upsideDown), yaw, 0f) * Vector3.forward;
            float away = distance;
            if (Target != null && aside > 0.001f)
            {
                // From the right, to where the loop winds, and from a little above the car's roof, so that nowhere on the way round the track is in between.
                view = Vector3.Slerp(view, -(Vector3.Cross(Vector3.up, heading) + 0.35f * Target.up).normalized, aside);
                away *= 1f + 0.4f * aside;
            }
            // Look slightly over the car, so that it does not cover what is ahead of it.
            Vector3 aim = focus + Vector3.up * (0.09f * Mathf.Min(distance, 12f) * Mathf.Cos(pitch * Mathf.Deg2Rad) * (1f - upsideDown));
            transform.position = Target != null ? Clear(focus, aim - focus - view * away) : aim - view * away;
            transform.rotation = Quaternion.LookRotation(aim - transform.position);
        }

        /// <summary>As far along the offset as possible without going through a wall.</summary>
        static Vector3 Clear(Vector3 from, Vector3 offset) =>
            Physics.SphereCast(from, Clearance, offset.normalized, out RaycastHit hit, offset.magnitude, Layers.WorldMask)
                ? from + offset.normalized * hit.distance
                : from + offset;
    }
}
