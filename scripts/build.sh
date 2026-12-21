#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/.deps/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "$ROOT/.deps/env.sh"
fi
if [[ ! -f "$ROOT/.deps/eigen/Eigen/Dense" ]]; then
  git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git "$ROOT/.deps/eigen"
fi
cmake_args=()
if [[ -n "${UNITREE_SDK2_PATH:-}" ]]; then
  cmake_args+=("-DUNITREE_SDK2_PATH=$UNITREE_SDK2_PATH")
fi
if [[ -n "${MUJOCO_PREFIX:-}" ]]; then
  cmake_args+=("-DMUJOCO_PREFIX=$MUJOCO_PREFIX")
fi
if [[ -n "${EIGEN3_INCLUDE_DIR:-}" ]]; then
  cmake_args+=("-DEIGEN3_INCLUDE_DIR=$EIGEN3_INCLUDE_DIR")
fi
cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release "${cmake_args[@]}" "$@"
cmake --build "$ROOT/build" --parallel 2
