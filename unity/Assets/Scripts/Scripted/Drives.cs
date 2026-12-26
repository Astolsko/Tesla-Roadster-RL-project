using System;
using UnityEngine;

namespace RocketCarRL
{
    /// <summary>
    /// What a pilot is told about its drive, in the axes of the arena that it was written for. On the course that is a small arena around its obstacle, so the
    /// same pilot flies it there.
    /// </summary>
    public interface IDrive
    {
        /// <summary>The car as seen from the middle of that arena.</summary>
        CarState See(in CarState world);

        /// <summary>Metres of platform ahead, to the right, behind and to the left of a car seen like that.</summary>
        void Edges(in CarState seen, Span<float> into);

        float Elapsed { get; }      // s since the pilot took over
        int Stage { get; }          // goals reached
        Goal Goal { get; }          // the current one
        float Rolled { get; }       // radians that the car had turned over when the pilot took over
    }

    /// <summary>A drive on a level of its own.</summary>
    public sealed class DriveOnLevel : IDrive
    {
        readonly Arena arena;
        readonly Episode episode;

        public DriveOnLevel(Arena arena, Episode episode) => (this.arena, this.episode) = (arena, episode);

        public CarState See(in CarState world) => world.SeenFrom(arena.Origin);
        public void Edges(in CarState seen, Span<float> into) => arena.EdgeDistances(seen.Position + arena.Origin, seen.Forward, into);
        public float Elapsed => episode.Elapsed;
        public int Stage => episode.Stage;
        public Goal Goal => episode.Goal.Moved(-arena.Origin);
        public float Rolled => episode.Given.Roll;
    }
}
