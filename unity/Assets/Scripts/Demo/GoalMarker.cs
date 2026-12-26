using UnityEngine;

namespace RocketCarRL
{
    /// <summary>Shows where to go next: a ring to stop in, the lines of a parking bay, or a frame round an opening to fly through.</summary>
    public sealed class GoalMarker : MonoBehaviour
    {
        public const float PoleHeight = 6f;

        public Transform Ring;
        public Transform Pole;         // to find the goal from afar
        public Transform[] Frame;      // left, right, bottom, top; each is a bar one metre long along y

        const float WidestFrame = 12f, Bar = 0.12f;    // m; a wider opening is a whole lane and needs no frame

        public void Show(Goal? goal)
        {
            bool place = goal is { Kind: not GoalKind.Gate }, bay = goal is { IsBay: true };
            Ring.gameObject.SetActive(place && !bay);
            Pole.gameObject.SetActive(place);
            if (place)
            {
                Quaternion turn = Quaternion.FromToRotation(Vector3.up, goal.Value.Normal);
                Ring.SetPositionAndRotation(goal.Value.Point, turn);
                Pole.SetPositionAndRotation(goal.Value.Point + PoleHeight / 2f * goal.Value.Normal, turn);
            }

            bool frame = bay || goal is { Kind: GoalKind.Gate } && goal.Value.Opening.x <= WidestFrame;
            for (int i = 0; i < Frame.Length; i++)
            {
                Frame[i].gameObject.SetActive(frame);
                if (!frame) continue;
                Goal g = goal.Value;
                if (bay)
                {
                    ShowLine(Frame[i], g, i);
                    continue;
                }
                Vector2 half = g.Opening / 2f;
                Vector3 at = i switch { 0 => new(-half.x, 0f), 1 => new(half.x, 0f), 2 => new(0f, -half.y), _ => new Vector3(0f, half.y) };
                Frame[i].SetPositionAndRotation(g.Point + g.Facing * at, g.Facing * Quaternion.Euler(0f, 0f, i < 2 ? 0f : 90f));
                // Deeper than the wall is thick, so that it shows on both sides
                Frame[i].localScale = new Vector3(Bar, (i < 2 ? g.Opening.y : g.Opening.x) + Bar, 1.1f);
            }
        }

        /// <summary>One side of a bay, flat on the floor: left, right, near end, far end.</summary>
        static void ShowLine(Transform bar, in Goal bay, int side)
        {
            Vector2 half = bay.Lines / 2f;
            Vector3 at = side switch { 0 => new(-half.x, 0f, 0f), 1 => new(half.x, 0f, 0f), 2 => new(0f, 0f, -half.y), _ => new Vector3(0f, 0f, half.y) };
            bar.SetPositionAndRotation(bay.Point + bay.Facing * at + 0.012f * Vector3.up, bay.Facing * Quaternion.Euler(0f, side < 2 ? 0f : 90f, 0f) * Quaternion.Euler(90f, 0f, 0f));
            bar.localScale = new Vector3(Bar, (side < 2 ? bay.Lines.y : bay.Lines.x) + Bar, 0.024f);
        }
    }
}
