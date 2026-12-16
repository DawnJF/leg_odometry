# G1 Leg Odometry

基于 Unitree G1 的 IMU 与关节编码器的三维腿部里程计。核心采用接触辅助右不变 EKF，支持传统控制器和 RL 控制器，不读取控制指令或仿真真值。

## 安装与运行

要求 Ubuntu、Python 3.11、C 构建工具。`setup_uv.sh` 自动安装 uv，优先复用本机 CycloneDDS 和 `~/unitree_sdk2_python`，缺失时才从源码安装。

```bash
cd ~/code/leg_odometry
bash setup_uv.sh
source .venv/bin/activate
```

启动 G1 DDS 在线里程计：

```bash
g1-leg-odometry \
  --net eth0 \
  --config g1.toml \
  --output results/test.csv
```

同时生成：

- `results/test.csv`：位置、速度、姿态、接触、滑移和滤波诊断量。
- `results/test_raw.csv`：原始 tick、29 关节 `q/dq`、IMU 和接触输入，可离线重放。

程序只订阅 `rt/lowstate`，不发送控制命令。按 Ctrl+C 停止，退出前会排空异步写入队列。

## 离线与验证

```bash
# 重放原始传感器记录
g1-leg-odometry-offline \
  --input results/test_raw.csv \
  --output results/replayed.csv \
  --config g1.toml

# 带真值的运动学步行验证
g1-leg-odometry-validate --duration 12 --dt 0.004

g1-leg-odometry-validate --duration 12 --dt 0.004 --slip

# 测试（开发依赖）
uv pip install --python .venv/bin/python -e '.[dev]'
pytest
```

## 项目结构

```text
leg_odometry/
├── src/leg_odometry/
│   ├── odometry.py          # 在线估计器主流程
│   ├── filter.py            # 接触辅助右不变 EKF
│   ├── contact.py           # 接触概率、超时恢复
│   ├── kinematics.py        # G1 正运动学与足端雅可比
│   ├── trajectory_io.py     # 轨迹、原始数据与离线读取
│   ├── dds_runner.py        # DDS 与异步 CSV 写入
│   ├── offline.py           # 离线重放
│   ├── validation.py        # 带真值运动学验证
│   └── resources/           # G1 模型与默认配置
├── tests/
├── docs/
│   ├── technical_solution.md
│   └── field_debugging_review.md
├── pyproject.toml
└── setup_uv.sh
```

## 文档

- [技术方案、数学模型、接口与调参](docs/technical_solution.md)
- [真机问题复盘、修复过程与后续计划](docs/field_debugging_review.md)

当前版本面向平地行走。纯足部扭转滑移、长时间腾空和非平地接触仍有观测限制，详见技术文档。
