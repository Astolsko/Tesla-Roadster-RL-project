#!/bin/bash
# Takes the pictures of the levels and draws the map of the full course again, all from the levels' own code.
# Writes artifacts/course_plan/ and configs/course_layout.json, which the graphs about the course are drawn on.
# usage: scripts/draw_course.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
OUT="$PWD/artifacts/course_plan"
mkdir -p "$OUT"
scripts/unity_batch.sh unity course_plan -executeMethod RocketCarRL.Portrait.CoursePlan -portraitTo "$OUT"
mv "$OUT/layout.json" configs/course_layout.json
PYTHONPATH=python "$ENV_DIR/bin/python" -m rocketcar.plot_course configs/course_layout.json "$OUT/map"
echo "drawn into $OUT"
