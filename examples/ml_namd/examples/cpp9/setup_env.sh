#!/bin/bash
# Install only into a dedicated environment, never into ALF.
set -euo pipefail
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
VENV=${VENV:-/users/pjlohr/.venvs/cpp9-namd}
PYTHON314=${PYTHON314:-/usr/projects/hpcsoft/pe/installs/cos3-x86_64-cc80/miniforge/26.9.4/bin/python}
if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv --python "$PYTHON314" "$VENV"
fi
uv pip install --python "$VENV/bin/python" -e "$REPO[tests]" pandas matplotlib scipy triton numba opt_einsum
uv pip freeze --python "$VENV/bin/python" > "$VENV/packages.txt"
"$VENV/bin/python" -c 'import sys,torch,triton,hippynn; assert sys.version_info >= (3,14); print(sys.version,torch.__version__,triton.__version__,hippynn.__file__)'
