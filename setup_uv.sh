#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
CYCLONE_VERSION="0.10.5"
SDK_COMMIT="814556d15970dd2ecf1c9984e845ca02ab07e206"
JOBS="${JOBS:-2}"
SYSTEM_PYTHON="${SYSTEM_PYTHON:-python3}"

if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    command -v curl >/dev/null 2>&1 || { echo "请先安装 curl" >&2; exit 1; }
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi

USE_SYSTEM_DDS=0
if "$SYSTEM_PYTHON" -c 'import sys; assert sys.version_info >= (3, 11); import cyclonedds; from unitree_sdk2py.utils.crc import CRC; CRC()' >/dev/null 2>&1; then
  USE_SYSTEM_DDS=1
fi

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  if ((USE_SYSTEM_DDS)); then
    uv venv --python "$(command -v "$SYSTEM_PYTHON")" --system-site-packages "$ROOT/.venv"
  else
    uv venv --python 3.11 --system-site-packages "$ROOT/.venv"
  fi
fi
PYTHON="$ROOT/.venv/bin/python"
CYCLONE_PREFIX="${CYCLONEDDS_HOME:-}"

if ((USE_SYSTEM_DDS)); then
  echo "复用系统 Python 中的 CycloneDDS 和 Unitree SDK"
  uv pip install --python "$PYTHON" -e "$ROOT"
else
  for tool in git cmake cc; do
    command -v "$tool" >/dev/null 2>&1 || {
      echo "缺少 $tool，请先执行：sudo apt install -y build-essential cmake git" >&2
      exit 1
    }
  done

  SDK_SOURCE=""
  for candidate in "${UNITREE_SDK_SOURCE:-}" "$HOME/unitree_sdk2_python"; do
    if [[ -n "$candidate" && -d "$candidate/unitree_sdk2py" ]]; then
      SDK_SOURCE="$candidate"
      break
    fi
  done

  FOUND_LOCAL_CYCLONE=0
  for candidate in "${CYCLONEDDS_HOME:-}" "$HOME/cyclonedds_ws/install/cyclonedds" "/usr/local"; do
    if [[ -n "$candidate" && -f "$candidate/include/dds/dds.h" \
          && -f "$candidate/lib/cmake/CycloneDDS/CycloneDDSConfig.cmake" ]]; then
      CYCLONE_PREFIX="$candidate"
      FOUND_LOCAL_CYCLONE=1
      break
    fi
  done

  if ((!FOUND_LOCAL_CYCLONE)); then
    echo "编译 CycloneDDS $CYCLONE_VERSION"
    DEPS="$ROOT/.deps"
    CYCLONE_SOURCE="$DEPS/cyclonedds"
    CYCLONE_BUILD="$DEPS/cyclonedds-build"
    mkdir -p "$DEPS"
    if [[ ! -d "$CYCLONE_SOURCE/.git" ]]; then
      git clone --depth 1 --branch "$CYCLONE_VERSION" \
        https://github.com/eclipse-cyclonedds/cyclonedds.git "$CYCLONE_SOURCE"
    fi
    cmake -S "$CYCLONE_SOURCE" -B "$CYCLONE_BUILD" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ROOT/.venv" \
      -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DENABLE_SECURITY=OFF -DENABLE_SHM=OFF
    cmake --build "$CYCLONE_BUILD" --target install --parallel "$JOBS"
    CYCLONE_PREFIX="$ROOT/.venv"
  fi

  export CYCLONEDDS_HOME="$CYCLONE_PREFIX"
  export CMAKE_PREFIX_PATH="$CYCLONE_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  export LD_LIBRARY_PATH="$CYCLONE_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  uv pip install --python "$PYTHON" -e "$ROOT" 'cyclonedds==0.10.2'

  if [[ -z "$SDK_SOURCE" ]]; then
    SDK_SOURCE="$ROOT/.deps/unitree_sdk2_python"
    if [[ ! -d "$SDK_SOURCE/.git" ]]; then
      git clone --filter=blob:none --no-checkout \
        https://github.com/unitreerobotics/unitree_sdk2_python.git "$SDK_SOURCE"
    fi
    git -C "$SDK_SOURCE" checkout --detach "$SDK_COMMIT"
  else
    echo "使用本机 Unitree SDK：$SDK_SOURCE"
  fi
  uv pip install --python "$PYTHON" --no-deps -e "$SDK_SOURCE"
fi

if [[ -n "$CYCLONE_PREFIX" ]]; then
  cat > "$ROOT/.venv/leg_odometry_env.sh" <<EOF
export CYCLONEDDS_HOME="$CYCLONE_PREFIX"
export LD_LIBRARY_PATH="$CYCLONE_PREFIX/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
EOF
  if ! grep -Fq 'leg_odometry_env.sh' "$ROOT/.venv/bin/activate"; then
    printf '\nsource "%s/.venv/leg_odometry_env.sh"\n' "$ROOT" >> "$ROOT/.venv/bin/activate"
  fi
fi

"$PYTHON" -c 'import numpy, mujoco, cyclonedds; from unitree_sdk2py.utils.crc import CRC; CRC(); print("Python 依赖和 Unitree SDK 安装成功")'
cat <<EOF

安装完成。之后运行：
  source "$ROOT/.venv/bin/activate"
  g1-leg-odometry --net eth0 --config g1.toml --output "$ROOT/results/test.csv"
EOF
