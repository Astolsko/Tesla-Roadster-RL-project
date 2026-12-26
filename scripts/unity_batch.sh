#!/bin/bash
# Run the Unity editor in batch mode and fail loudly.
#
# usage: scripts/unity_batch.sh <project-dir> <log-name> [--expect-build | --tests EditMode|PlayMode] [unity args...]
#
# Unity can exit 0 after a failed build and can bury compile errors in thousands of log lines, so
# the log is always searched as well as the exit code. --expect-build also requires the
# "Build Finished, Result: Success" line. --tests runs the Unity Test Framework and prints each failure.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/versions.env"
UNITY="/Applications/Unity/Hub/Editor/$UNITY_VERSION/Unity.app/Contents/MacOS/Unity"

[ $# -ge 2 ] || { sed -n '4,9p' "$0"; exit 64; }
PROJECT="$(cd "$1" && pwd)" || exit 66
LOG="$ROOT/logs/$2.log"
shift 2
EXPECT_BUILD=0
TESTS=""
if [ "${1:-}" = "--expect-build" ]; then EXPECT_BUILD=1; shift; fi
if [ "${1:-}" = "--tests" ]; then TESTS="$2"; shift 2; fi

[ -x "$UNITY" ] || { echo "FAIL: Unity $UNITY_VERSION not found at $UNITY"; exit 69; }

# A stale lock file can survive a crash, so only a lock held by a live process counts.
LOCK="$PROJECT/Temp/UnityLockfile"
if [ -e "$LOCK" ] && lsof -t -- "$LOCK" >/dev/null 2>&1; then
  echo "FAIL: this project is already open in Unity (pid $(lsof -t -- "$LOCK" | tr '\n' ' ')). Close it first."
  exit 75
fi

mkdir -p "$ROOT/logs"
START=$SECONDS
if [ -n "$TESTS" ]; then
  RESULTS="${LOG%.log}.xml"
  rm -f "$RESULTS"
  # The test runner quits by itself; -quit would stop it before it starts.
  "$UNITY" -batchmode -nographics -projectPath "$PROJECT" -logFile "$LOG" \
    -runTests -testPlatform "$TESTS" -testResults "$RESULTS" "$@"
else
  "$UNITY" -batchmode -quit -projectPath "$PROJECT" -logFile "$LOG" "$@"
fi
CODE=$?
echo "Unity exit code $CODE after $((SECONDS - START)) s, log: logs/$(basename "$LOG")"

FAILED=0
[ $CODE -eq 0 ] || FAILED=1

if grep -q 'error CS' "$LOG"; then
  FAILED=1
  echo "--- compile errors"
  grep 'error CS' "$LOG" | sort -u | head -20
fi

if [ -n "$TESTS" ]; then
  python3 -I "$ROOT/scripts/test_summary.py" "$RESULTS" || FAILED=1
fi

# "Start importing" lines name files such as ValidationExceptions.json, which are not errors.
EXCEPTIONS="$(grep -n 'Exception' "$LOG" | grep -v ':Start importing ' | cut -c1-220 | sort -u -t: -k2 | head -20)"
if [ -n "$EXCEPTIONS" ]; then
  echo "--- lines mentioning an exception (review these)"
  echo "$EXCEPTIONS"
fi

if [ $EXPECT_BUILD -eq 1 ]; then
  if grep -q 'Build Finished, Result: Success' "$LOG"; then
    grep 'Build Finished' "$LOG" | tail -1
  else
    FAILED=1
    echo "--- no successful build in the log"
    grep -nE 'Build Finished|Error building|BuildFailed' "$LOG" | head
  fi
fi

if [ $FAILED -ne 0 ]; then
  echo "--- last lines of the log"
  tail -25 "$LOG"
  echo "RESULT: FAIL"
  exit 1
fi
echo "RESULT: OK"
