using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// Everything you see of a car: wheels that follow the suspension, and flames as long as the thrust is strong.
    /// It only reads the car. Training without graphics removes it.
    /// </summary>
    public sealed class CarVisuals : MonoBehaviour
    {
        public Renderer Body;         // its first material is the paint
        public Transform[] Wheels;    // pivots at the wheel centres
        public Transform[] Flames;    // corner nozzles; each flame is 1 m long at scale 1
        public Transform MainFlame;

        const float CornerFlameLength = 1f, MainFlameLength = 2.2f;     // m at full thrust
        const float HighestWheel = 0.05f;                               // m below full compression: keeps the tyre inside its arch
        const float SteerShown = 0.6f;                                  // of the real angle: at full lock the tyres would leave their arches
        const float FollowTime = 0.03f;                                 // s
        const float VanishTime = 0.45f;                                 // s
        static readonly Color Spent = new(0.33f, 0.35f, 0.38f);

        readonly float[] drop = new float[4], spin = new float[4], flame = new float[5];
        RocketCar car;
        MaterialPropertyBlock tint;
        float vanishing = -1f;

        void Awake()
        {
            car = GetComponentInParent<RocketCar>();
            for (int i = 0; i < 4; i++) drop[i] = CarSpec.WheelMounts[i].y + CarSpec.RestHeight - CarSpec.WheelRadius;
        }

        void LateUpdate() => Refresh(Time.deltaTime);

        public void Refresh(float dt)
        {
            if (vanishing >= 0f)
            {
                vanishing += dt / VanishTime;
                transform.localScale = Vector3.one * Mathf.Clamp01(1f - vanishing * vanishing);
                if (vanishing >= 1f) gameObject.SetActive(false);
            }
            float follow = 1f - Mathf.Exp(-dt / FollowTime);
            for (int i = 0; i < 4; i++)
            {
                drop[i] = Mathf.Lerp(drop[i], Mathf.Max(HighestWheel, CarSpec.SuspensionTravel - car.Wheels[i].Compression), follow);
                spin[i] = Mathf.Repeat(spin[i] + car.WheelSpeed[i] / CarSpec.WheelRadius * Mathf.Rad2Deg * dt, 360f);
                Wheels[i].localPosition = CarSpec.WheelMounts[i] + Vector3.down * drop[i];
                Wheels[i].localRotation = Quaternion.Euler(0f, i < 2 ? SteerShown * car.SteerAngle : 0f, 0f) * Quaternion.Euler(spin[i], 0f, 0f);
                Stretch(Flames[i], i, car.Command.Corner(i) * CornerFlameLength, follow);
            }
            Stretch(MainFlame, 4, car.Command.Main * MainFlameLength, follow);
        }

        void Stretch(Transform nozzle, int i, float length, float follow)
        {
            flame[i] = Mathf.Lerp(flame[i], length, follow);
            float flicker = 0.85f + 0.3f * Mathf.PerlinNoise(Time.time * 25f, i * 7.3f);
            nozzle.gameObject.SetActive(flame[i] > 0.03f);
            nozzle.localScale = new Vector3(1f, 1f, flame[i] * flicker);
        }

        // ---- in a crowd

        public void Repaint(Material paint)
        {
            Material[] parts = Body.sharedMaterials;
            parts[0] = paint;
            Body.sharedMaterials = parts;
        }

        /// <summary>Shrinks away: this car has made it.</summary>
        public void Vanish() => vanishing = 0f;

        /// <summary>Loses its colour: this car has failed.</summary>
        public void Fade()
        {
            tint ??= new MaterialPropertyBlock();
            tint.SetColor("_Color", Spent);
            Body.SetPropertyBlock(tint, 0);
        }

        public void Restore()
        {
            vanishing = -1f;
            transform.localScale = Vector3.one;
            gameObject.SetActive(true);
            Body.SetPropertyBlock(null, 0);
        }
    }
}
