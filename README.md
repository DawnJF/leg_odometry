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

如需同时启动前端 3D 实时路径页面，配置一个本机可访问的 IP（例如本机 `0.0.0.0:8080` 或指定网卡 IP）：

```bash
g1-leg-odometry \
  --net eth0 \
  --config g1.toml \
  --output results/test.csv \
  --web-ui 0.0.0.0:8080
```

浏览器打开 `http://<配置的 IP>:8080/` 即可看到实时 3D 路径；轨迹会永久保留、颜色渐变表示历史，左键旋转、右键/Shift+左键平移、滚轮缩放。不配置 `--web-ui` 时不会启动网页，也不会向外发送数据。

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

# 离线回放并同步推送到 3D 前端页面
g1-leg-odometry-offline \
  --input results/test_raw.csv \
  --output results/tmp_replayed.csv \
  --config g1.toml \
  --web-ui 0.0.0.0:8080 \
  --keep-open

# 带真值的运动学步行验证
g1-leg-odometry-validate --duration 12 --dt 0.004

g1-leg-odometry-validate --duration 12 --dt 0.004 --slip

# 测试（开发依赖）
uv pip install --python .venv/bin/python -e '.[dev]'
pytest
```

`0.0.0.0` 是服务监听地址。浏览器与程序在同一台电脑时打开 `http://127.0.0.1:8080/`；从局域网另一台电脑访问时使用运行程序的电脑 IP。离线回放指定 `--keep-open` 后，完整轨迹会保留在服务端，回放结束后才打开的浏览器也能加载；看完按 Ctrl+C 停止服务。不加该参数时，回放结束会关闭 Web 服务。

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
│   ├── web_ui.py            # 前端实时路径页面与 SSE 推送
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
