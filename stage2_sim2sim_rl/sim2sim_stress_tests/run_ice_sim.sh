#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
GO2_DIR="$REPO_ROOT/third_party/unitree_mujoco/unitree_robots/go2"
SIM_BIN="$REPO_ROOT/third_party/unitree_mujoco/simulate/build/unitree_mujoco"

if [ ! -x "$SIM_BIN" ]; then
  echo "[ERROR] 未找到 $SIM_BIN，请先完成 Issue #2 的 unitree_mujoco 编译。" >&2
  exit 1
fi

ln -sfn "$SCRIPT_DIR/scene_ice.xml" "$GO2_DIR/scene_ice.xml"
echo "[INFO] Linked ice scene (friction=0.25, priority=1) -> $GO2_DIR/scene_ice.xml"
echo "[INFO] Launching unitree_mujoco on ICE floor..."
cd "$(dirname "$SIM_BIN")"
exec ./unitree_mujoco -r go2 -s scene_ice.xml
