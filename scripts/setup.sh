#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS="$ROOT/.deps"
ARCH="$(uname -m)"
BUILD=1
if [[ "${1:-}" == "--no-build" ]]; then
  BUILD=0
elif [[ $# -gt 0 ]]; then
  echo "用法：bash scripts/setup.sh [--no-build]" >&2
  exit 2
fi
if [[ "$ARCH" != "x86_64" && "$ARCH" != "aarch64" ]]; then
  echo "当前架构 $ARCH 暂无预编译依赖，请手动准备 MuJoCo、Unitree SDK 和 CycloneDDS。" >&2
  exit 1
fi
mkdir -p "$DEPS"

missing=()
for tool in git cmake g++ curl tar; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if ((${#missing[@]})); then
  echo "缺少构建工具：${missing[*]}" >&2
  echo "Ubuntu 可执行：sudo apt update && sudo apt install -y build-essential cmake git curl tar" >&2
  exit 1
fi

if [[ ! -f "$DEPS/eigen/Eigen/Dense" ]]; then
  echo "下载 Eigen 3.4.0"
  git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git "$DEPS/eigen"
fi

sdk="${UNITREE_SDK2_PATH:-}"
for candidate in "$sdk" "$HOME/code/unitree_sdk2" "$HOME/unitree_sdk2" "$DEPS/unitree_sdk2"; do
  if [[ -n "$candidate" && -f "$candidate/include/unitree/robot/channel/channel_subscriber.hpp" ]]; then
    sdk="$candidate"
    break
  fi
done
if [[ ! -f "$sdk/include/unitree/robot/channel/channel_subscriber.hpp" && -d "$HOME/code" ]]; then
  while IFS= read -r -d '' header; do
    candidate="${header%/include/unitree/robot/channel/channel_subscriber.hpp}"
    if [[ -f "$candidate/lib/$ARCH/libunitree_sdk2.a" && -f "$candidate/thirdparty/lib/$ARCH/libddsc.so" ]]; then
      sdk="$candidate"
      break
    fi
  done < <(find "$HOME/code" -maxdepth 12 -type f \
    -path '*/unitree_sdk2/include/unitree/robot/channel/channel_subscriber.hpp' -print0)
fi
if [[ -f "$sdk/include/unitree/robot/channel/channel_subscriber.hpp" ]]; then
  echo "复用已存在的 Unitree C++ SDK：$sdk"
fi
if [[ ! -f "$sdk/include/unitree/robot/channel/channel_subscriber.hpp" ]]; then
  echo "下载 Unitree C++ SDK"
  git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2.git "$DEPS/unitree_sdk2"
  sdk="$DEPS/unitree_sdk2"
fi
if [[ ! -f "$sdk/lib/$ARCH/libunitree_sdk2.a" || ! -f "$sdk/thirdparty/lib/$ARCH/libddsc.so" ]]; then
  echo "Unitree SDK 在 $sdk 缺少 $ARCH 预编译库：" >&2
  echo "  $sdk/lib/$ARCH/libunitree_sdk2.a" >&2
  echo "  $sdk/thirdparty/lib/$ARCH/libddsc.so" >&2
  echo "请用 UNITREE_SDK2_PATH 指向含预编译库的 SDK，或按 SDK 文档自行编译。" >&2
  exit 1
fi

mujoco="${MUJOCO_PREFIX:-}"
for candidate in \
  "$mujoco" \
  "$DEPS/mujoco" \
  "$HOME/miniconda3/envs/g1wbc/lib/python3.11/site-packages/mujoco" \
  "/usr/local" \
  "/usr"; do
  if [[ -n "$candidate" && -f "$candidate/include/mujoco/mujoco.h" ]]; then
    mujoco="$candidate"
    break
  fi
done
if [[ ! -f "$mujoco/include/mujoco/mujoco.h" ]]; then
  version="3.3.7"
  package="mujoco-$version-linux-$ARCH.tar.gz"
  url="https://github.com/google-deepmind/mujoco/releases/download/$version/$package"
  download="$DEPS/$package"
  echo "下载 MuJoCo $version ($ARCH)"
  curl -fL --retry 3 --connect-timeout 20 "$url" -o "$download"
  unpack="$DEPS/mujoco-unpack"
  rm -rf "$unpack"
  mkdir -p "$unpack"
  tar -xzf "$download" -C "$unpack"
  package_dir=""
  for candidate in "$unpack"/*; do
    if [[ -d "$candidate" && -f "$candidate/include/mujoco/mujoco.h" ]]; then
      package_dir="$candidate"
      break
    fi
  done
  if [[ -z "$package_dir" ]]; then
    echo "MuJoCo 压缩包结构不符合预期：$download" >&2
    exit 1
  fi
  rm -rf "$DEPS/mujoco"
  mv "$package_dir" "$DEPS/mujoco"
  rm -rf "$unpack" "$download"
  mujoco="$DEPS/mujoco"
fi

mujoco_libdir="$mujoco"
if compgen -G "$mujoco/lib/libmujoco.so*" >/dev/null; then
  mujoco_libdir="$mujoco/lib"
fi
if ! compgen -G "$mujoco_libdir/libmujoco.so*" >/dev/null; then
  echo "MuJoCo 在 $mujoco 缺少动态库。" >&2
  exit 1
fi

cat > "$DEPS/env.sh" <<EOF
export UNITREE_SDK2_PATH="$sdk"
export MUJOCO_PREFIX="$mujoco"
export MUJOCO_LIBRARY_DIR="$mujoco_libdir"
export EIGEN3_INCLUDE_DIR="$DEPS/eigen"
export LD_LIBRARY_PATH="$mujoco_libdir:$sdk/thirdparty/lib/$ARCH\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
EOF

echo "环境检查完成："
echo "  Unitree SDK: $sdk"
echo "  MuJoCo:      $mujoco"
echo "  Eigen:       $DEPS/eigen"
echo "  环境文件:    $DEPS/env.sh"
# shellcheck disable=SC1090
source "$DEPS/env.sh"
if ((BUILD)); then
  bash "$ROOT/scripts/build.sh"
else
  echo "执行 source $DEPS/env.sh 后可复用当前环境。"
fi
