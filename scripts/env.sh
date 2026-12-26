# Read by the other scripts: the versions, and where the conda environment is.
# It is the active environment if that is ours, otherwise the one in ~/miniforge3. For any other place set ENV_DIR.
source "$(dirname "${BASH_SOURCE[0]}")/../versions.env"
if [ -z "${ENV_DIR:-}" ]; then
  if [ "${CONDA_DEFAULT_ENV:-}" = "$CONDA_ENV" ]; then ENV_DIR="$CONDA_PREFIX"; else ENV_DIR="$HOME/miniforge3/envs/$CONDA_ENV"; fi
fi
