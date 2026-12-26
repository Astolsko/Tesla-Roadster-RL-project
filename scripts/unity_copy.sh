#!/bin/bash
# Make sure a second seat at the Unity project exists and print its path, so that several test groups can run at once.
# usage: scripts/unity_copy.sh <name>
# Unity locks a project while it uses it. A seat shares the real Assets, Packages and ProjectSettings through links and
# has only its own Library, an APFS clone that takes seconds and almost no disk space. It sits next to unity/ because the
# ML-Agents package is referenced by a relative path.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SEAT="$ROOT/.unity_$1"
mkdir -p "$SEAT"
for part in Assets Packages ProjectSettings; do
  [ -e "$SEAT/$part" ] || ln -s "../unity/$part" "$SEAT/$part"
done
[ -d "$SEAT/Library" ] || cp -Rc "$ROOT/unity/Library" "$SEAT/Library"
echo "$SEAT"
