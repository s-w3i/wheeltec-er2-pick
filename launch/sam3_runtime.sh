#!/usr/bin/env bash
set -e
source "${VISION_ROOT:-$HOME/vision}/install/local_setup.bash"
venv="${VISION_VENV:-$HOME/sam3_ws/.venv}"
source "$venv/bin/activate"
export LD_LIBRARY_PATH="$venv/lib/python3.12/site-packages/torch/lib:/usr/local/cuda-13.2/lib64:${LD_LIBRARY_PATH:-}"
exec "$venv/bin/python" "$@"
