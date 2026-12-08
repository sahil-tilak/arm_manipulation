#!/usr/bin/env bash
# One-time setup from a fresh clone: venv + packages + SO-101 model.
# Needs: sudo apt install python3.12-venv   (run once, by hand)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! python3 -c "import ensurepip" 2>/dev/null; then
    echo "ERROR: python3 venv support is missing. Run:  sudo apt install python3.12-venv" >&2
    exit 1
fi

python3 -m venv .venv
# Tell colcon (ROS build tool) to skip this folder. Keeps ~/ros2_ws builds unchanged.
touch .venv/COLCON_IGNORE
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

"$ROOT/scripts/fetch_so101.sh"

echo
echo "Done. Next:  source .venv/bin/activate"
