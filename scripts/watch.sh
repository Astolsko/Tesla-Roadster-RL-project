#!/bin/bash
# Watch many cars at once with the brains of a training run, also while it is still training: every new brain is taken up.
# usage: scripts/watch.sh <run id>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/env.sh"
RUN="$ROOT/artifacts/${1:?which run? For example: scripts/watch.sh Drive_s1_10min}"
[ -f "$RUN/models/brains.json" ] || { echo "$RUN has no saved brains yet"; exit 1; }
LEVEL="$(PYTHONPATH="$ROOT/python" "$ENV_DIR/bin/python" -c '
import json, sys
from rocketcar.paths import Run
run = Run(sys.argv[1])
try: run.check_fit()
except ValueError as problem: sys.exit(str(problem))
print(json.loads(run.meta.read_text())["level"])' "$1")"
# Started directly, not with `open`: the app then reads the project folder with the terminal's permission.
exec "$ROOT/builds/RocketCar.app/Contents/MacOS/Rocket Car" --level "$LEVEL" --crowd 1 --brains "$RUN/models" -logFile "$ROOT/logs/watch.log" > /dev/null
