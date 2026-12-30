#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC_PY="${ISAAC_PY:-$ROOT/../IsaacSim63/bin/python}"
export OMNI_KIT_ACCEPT_EULA=YES
"$ISAAC_PY" "$ROOT/scripts/build_scenes.py" "$@"
