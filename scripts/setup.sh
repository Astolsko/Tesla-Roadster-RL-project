#!/bin/bash
# Install the toolchain: ML-Agents clone, conda environment, Python packages, lock file. Unity itself is installed by hand, see docs/installation.md.
# Safe to run again: every step is skipped or repeated harmlessly if already done.
set -euo pipefail
cd "$(dirname "$0")/.."
source versions.env

CONDA="${CONDA_EXE:-$HOME/miniforge3/bin/conda}"
[ -x "$CONDA" ] || { echo "conda was not found. Install Miniforge first (https://conda-forge.org/download), or set CONDA_EXE to where conda is."; exit 1; }
ENV_PREFIX="$("$CONDA" info --base)/envs/$CONDA_ENV"
PY="$ENV_PREFIX/bin/python"
MLA=third_party/ml-agents

mkdir -p builds checkpoints logs third_party

# Partial, sparse clone: about 50 MB instead of 170 MB. Left out are the other example games, package
# documentation and translations. Git fetches any of them on demand:
#   git -C third_party/ml-agents sparse-checkout add <dir>
MLA_DIRS=(ml-agents ml-agents-envs ml-agents-trainer-plugin config
  com.unity.ml-agents/Runtime com.unity.ml-agents/Editor com.unity.ml-agents/Plugins
  Project/Packages Project/ProjectSettings Project/Assets/ML-Agents/Editor
  Project/Assets/ML-Agents/Examples/3DBall Project/Assets/ML-Agents/Examples/SharedAssets)

# On a slow link a connection can stall for good. Give up after 45 s without data and try again.
retry() { local n; for n in 1 2 3 4 5; do "$@" && return 0; echo "attempt $n of 5 failed: $*" >&2; sleep 3; done; return 1; }
GIT=(git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=45)

if [ ! -d "$MLA/.git" ]; then
  retry "${GIT[@]}" clone --quiet --depth 1 --single-branch --branch "$ML_AGENTS_BRANCH" \
    --filter=blob:none --sparse "$ML_AGENTS_REPO" "$MLA"
fi
# The branch can move, so the recorded commit is what counts.
if [ "$(git -C "$MLA" rev-parse HEAD)" != "$ML_AGENTS_COMMIT" ]; then
  retry "${GIT[@]}" -C "$MLA" fetch --quiet --depth 1 origin "$ML_AGENTS_COMMIT"
  retry "${GIT[@]}" -C "$MLA" checkout --quiet "$ML_AGENTS_COMMIT"
fi
retry "${GIT[@]}" -C "$MLA" sparse-checkout set "${MLA_DIRS[@]}"
echo "ML-Agents at $(git -C "$MLA" rev-parse HEAD)"

if [ ! -x "$PY" ]; then
  "$CONDA" env create --quiet --name "$CONDA_ENV" --file environment.yml
fi

# Wheels only, so a missing arm64 wheel fails here instead of starting a long source build.
"$PY" -m pip install --quiet --disable-pip-version-check --only-binary :all: -r requirements.txt
"$PY" -m pip install --quiet --disable-pip-version-check -c requirements.txt "./$MLA/ml-agents-envs" "./$MLA/ml-agents"
# Our own package, linked in place: trainer plugin, launcher, evaluation and graphs.
"$PY" -m pip install --quiet --disable-pip-version-check --no-deps --no-build-isolation -e ./python

# The grpcio 1.53.2 wheel uses CoreFoundation without linking to it. python.org builds happen to have it
# loaded already; conda builds do not, and "import grpc" fails with "symbol not found '_CFRelease'".
# A .pth line runs at every interpreter start, so trainer subprocesses are covered too.
# (conda-forge has no grpcio 1.48.2 for arm64 Python 3.10; its nearest builds downgrade 34 packages.)
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
echo 'import ctypes; ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")' \
  > "$SITE/rocketcar_corefoundation.pth"

# That wheel is also labelled x86_64 inside although it contains arm64, so pip check calls it unsupported.
# Accept exactly that one line. The import check below is what proves it works.
ISSUES="$("$PY" -m pip check | grep -vxF -e 'No broken requirements found.' \
  -e 'grpcio 1.53.2 is not supported on this platform' || true)"
[ -z "$ISSUES" ] || { echo "pip check: $ISSUES"; exit 1; }

"$PY" - <<'PYEOF'
import importlib, platform
assert platform.machine() == "arm64", platform.machine()
for name in ("grpc", "google.protobuf", "numpy", "torch", "onnx", "onnxruntime", "tensorboard", "gymnasium", "pettingzoo",
             "h5py", "pandas", "scipy", "matplotlib", "seaborn", "PIL", "psutil", "pytest", "tqdm", "yaml",
             "mlagents_envs", "mlagents.trainers"):
    importlib.import_module(name)
print("All packages import on arm64 Python", platform.python_version())
PYEOF

# The two local packages are recorded by commit: their file:// paths would only work on this computer.
{
  echo "# Exact installed set, written by scripts/setup.sh. Python 3.10.12, macOS arm64."
  echo "# Plus mlagents-envs and mlagents from ml-agents commit $ML_AGENTS_COMMIT ($ML_AGENTS_BRANCH)."
  "$PY" -m pip list --format=freeze --disable-pip-version-check --exclude mlagents --exclude mlagents-envs --exclude rocketcar --exclude pip --exclude wheel
} > requirements.lock.txt
echo "Wrote requirements.lock.txt ($(grep -c '==' requirements.lock.txt) packages)"
if [ "$ENV_PREFIX" != "$HOME/miniforge3/envs/$CONDA_ENV" ]; then
  echo "Your conda is not in ~/miniforge3. Run \"conda activate $CONDA_ENV\" before the other make commands, or add ENV_DIR=$ENV_PREFIX to them."
fi
