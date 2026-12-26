#!/bin/bash
# Fly every scripted manoeuvre in the built app, film it, and join the films into one captioned video.
# usage: scripts/film_manoeuvres.sh <output-folder> [starts-per-manoeuvre]
# Paths given to the app must be absolute: a macOS player starts in the folder that holds the .app.
# Exits non-zero if any flight fails. Each manoeuvre runs in its own process, at the same time.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
OUT="${1:?output folder}"; STARTS="${2:-20}"
APP="builds/RocketCar.app/Contents/MacOS/Rocket Car"
FFMPEG="${FFMPEG:-$ENV_DIR/bin/ffmpeg}"
FONT=/System/Library/Fonts/Helvetica.ttc
FPS=50
[ -x "$APP" ] || { echo "No build. Run: make build"; exit 1; }

FRAMES="$(mktemp -d)"
trap 'rm -rf "$FRAMES"' EXIT
mkdir -p "$OUT/data" "$OUT/videos" logs

PIDS=()
for ID in hover wall roll ceiling; do
  "$APP" -batchmode --manoeuvre $ID --starts "$STARTS" --out "$FRAMES/$ID-data" --record "$FRAMES" --fps $FPS \
    -logFile "$PWD/logs/film_$ID.log" >/dev/null &
  PIDS+=($!)
done
FAILED=0
for PID in "${PIDS[@]}"; do wait "$PID" || FAILED=1; done
grep -h '^MANOEUVRE' logs/film_{hover,wall,roll,ceiling}.log || true

echo "manoeuvre,seed,passed,seconds,failure" > "$OUT/data/manoeuvres.csv"
for ID in hover wall roll ceiling; do
  tail -n +2 "$FRAMES/$ID-data/manoeuvres.csv" >> "$OUT/data/manoeuvres.csv"
  cp "$FRAMES/$ID-data/telemetry_$ID.csv" "$OUT/data/"
done

caption() { # title, then a second line
  printf "drawbox=y=0:w=iw:h=92:color=0x11151c@0.72:t=fill,drawtext=fontfile=%s:text='%s':x=28:y=18:fontsize=32:fontcolor=white,drawtext=fontfile=%s:text='%s':x=28:y=58:fontsize=20:fontcolor=0xd5dbe3" "$FONT" "$1" "$FONT" "$2"
}
encode() { # id, title, detail; holds the last frame for one second
  "$FFMPEG" -y -loglevel error -framerate $FPS -i "$FRAMES/$1/%05d.jpg" \
    -vf "$(caption "$2" "$3"),tpad=stop_mode=clone:stop_duration=1,format=yuv420p" \
    -c:v libx264 -crf 19 -preset medium "$FRAMES/$1.mp4" &
}
encode hover   'Hover' 'Hold 3 m height for 5 s'
encode wall    'Jump a 4 m wall' 'Clear it without touching, then park in the ring behind it'
encode roll    'One full roll' 'Turn 360 degrees in the air and land on the wheels'
encode ceiling 'Stick to a 12 m ceiling' 'Half-roll, hold on by suction, drive 5 m, let go and land'
wait
for ID in hover wall roll ceiling; do echo "file '$FRAMES/$ID.mp4'"; done > "$FRAMES/list.txt"
"$FFMPEG" -y -loglevel error -f concat -safe 0 -i "$FRAMES/list.txt" -c copy -movflags +faststart "$OUT/videos/manoeuvres.mp4"
echo "Wrote $OUT/videos/manoeuvres.mp4"
exit $FAILED
