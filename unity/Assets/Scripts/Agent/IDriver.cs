namespace RocketCarRL
{
    /// <summary>Anyone who can fill in the eight actions: a person, a script, or later an exported brain.</summary>
    public interface IDriver
    {
        void Decide(in CarState state, float[] actions);
    }
}
