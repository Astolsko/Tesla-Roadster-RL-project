#!/bin/bash
# Smoke test of the toolchain: build the bundled 3DBall example from the command line, train it, plot its reward.
# If this works, so does the installation. usage: scripts/smoke_3dball.sh [all|build|train|plot]     (RUN_ID and SEED can be set in the environment)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

STEP="${1:-all}"
RUN_ID="${RUN_ID:-3DBall_s1}"
SEED="${SEED:-1}"
BIN="$ENV_DIR/bin"
MLA=third_party/ml-agents
PROJ=third_party/3dball-project

# Runs are never overwritten. Check now, not after a two-minute build.
if [ "$STEP" != plot ] && [ "$STEP" != build ] && [ -e "checkpoints/$RUN_ID" ]; then
  echo "checkpoints/$RUN_ID already exists. Choose a new name, for example: make smoke RUN_ID=${RUN_ID}_b"
  exit 1
fi

if [ "$STEP" = all ] || [ "$STEP" = build ]; then
  # Build from a trimmed copy, so the clone that Python and our own project share stays untouched.
  # ModelCarousel is a video-capture helper that 3DBall does not use; it needs the Recorder package.
  mkdir -p "$PROJ"
  rsync -a --delete --exclude /Library --exclude /Temp --exclude /Logs --exclude /UserSettings \
    --exclude packages-lock.json --exclude 'ModelCarousel.cs*' "$MLA/Project/" "$PROJ/"

  # The original manifest pulls in a Linux toolchain, FBX and the Recorder: hundreds of MB that 3DBall
  # never touches. These versions all ship inside the editor, so nothing is downloaded.
  cat > "$PROJ/Packages/manifest.json" <<'EOF'
{
  "dependencies": {
    "com.unity.ai.inference": "2.6.1",
    "com.unity.burst": "1.8.31",
    "com.unity.collections": "2.7.1",
    "com.unity.dt.app-ui": "2.3.3",
    "com.unity.mathematics": "1.3.3",
    "com.unity.ml-agents": "file:../../ml-agents/com.unity.ml-agents",
    "com.unity.nuget.mono-cecil": "1.11.6",
    "com.unity.nuget.newtonsoft-json": "3.2.2",
    "com.unity.test-framework": "1.6.0",
    "com.unity.test-framework.performance": "3.7.0",
    "com.unity.ugui": "2.0.0",
    "com.unity.modules.animation": "1.0.0",
    "com.unity.modules.audio": "1.0.0",
    "com.unity.modules.imageconversion": "1.0.0",
    "com.unity.modules.imgui": "1.0.0",
    "com.unity.modules.jsonserialize": "1.0.0",
    "com.unity.modules.particlesystem": "1.0.0",
    "com.unity.modules.physics": "1.0.0",
    "com.unity.modules.physics2d": "1.0.0",
    "com.unity.modules.ui": "1.0.0",
    "com.unity.modules.uielements": "1.0.0"
  }
}
EOF

  scripts/unity_batch.sh "$PROJ" build_3dball --expect-build -buildTarget StandaloneOSX \
    -executeMethod Unity.MLAgents.StandaloneBuildTest.BuildStandalonePlayerOSX \
    --mlagents-build-output-path "$PWD/builds/3DBall.app" \
    --mlagents-build-scene-path Assets/ML-Agents/Examples/3DBall/Scenes/3DBall.unity
fi

if [ "$STEP" = all ] || [ "$STEP" = train ]; then
  caffeinate -i "$BIN/mlagents-learn" "$MLA/config/ppo/3DBall.yaml" --run-id="$RUN_ID" \
    --results-dir=checkpoints --env=builds/3DBall --no-graphics --seed="$SEED" 2>&1 | tee "logs/train_$RUN_ID.log"
fi

if [ "$STEP" = all ] || [ "$STEP" = plot ]; then
  "$BIN/python" scripts/plot_smoke.py --run-dir "checkpoints/$RUN_ID" --out "artifacts/$RUN_ID" --seed "$SEED"
fi
