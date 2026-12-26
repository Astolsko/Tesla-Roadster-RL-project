namespace RocketCarRL
{
    /// <summary>The scripted pilot that solves a level, for the levels that have one.</summary>
    public static class Pilots
    {
        public static IDriver For(Arena arena, Episode episode) => arena.Level switch
        {
            LevelDrive => new GoalDriver(arena, episode),
            LevelZigzag => new ZigzagPilot(arena, episode),
            LevelLoop => new LoopPilot(arena, episode),
            LevelRoll => new RollPilot(arena, episode),      // before LevelWall, of which it is a kind
            LevelWall => new WallPilot(arena, episode),
            LevelCeiling => new CeilingPilot(new DriveOnLevel(arena, episode)),
            LevelHole => new HolePilot(new DriveOnLevel(arena, episode)),
            LevelSlot => new SlotPilot(new DriveOnLevel(arena, episode)),
            LevelCarPark => new BayPilot(new DriveOnLevel(arena, episode)),
            LevelTraffic => new TrafficPilot(arena, episode),
            LevelCourse => new CoursePilot(arena, episode),
            _ => null,
        };
    }
}
