using System.IO;
using RocketCarRL;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

/// <summary>Command-line builds: -executeMethod BuildScripts.BuildMacOS. In the global namespace so the name stays short.</summary>
public static class BuildScripts
{
    [MenuItem("Rocket Car/Build for macOS")]
    public static void BuildMacOS()
    {
        ProjectSetup.Run();
        UnityEditor.OSXStandalone.UserBuildSettings.architecture = OSArchitecture.ARM64;
        BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { ProjectSetup.ScenePath },
            locationPathName = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "..", "builds", "RocketCar.app")),
            target = BuildTarget.StandaloneOSX,
            targetGroup = BuildTargetGroup.Standalone,
        });
        if (report.summary.result != BuildResult.Succeeded)
            throw new BuildFailedException($"Build {report.summary.result} with {report.summary.totalErrors} errors");
    }
}
