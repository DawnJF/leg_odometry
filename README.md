# G1 C++ Leg Odometry

基于 Unitree G1 的 IMU 与关节编码器的全频三维腿部里程计。估计器、在线采集、离线回放和 Web 服务均使用 C++，Web 页面为静态 HTML/JavaScript。

## 环境设置与构建

项目不需要 `uv` 或 Python 虚拟环境。初始化脚本会检查编译工具、Eigen 3.4、MuJoCo、Unitree C++ SDK 和 CycloneDDS，优先复用现有安装，缺失时自动下载到项目 `.deps/`，随后完成构建：

```bash
cd ~/code/leg_odometry
bash scripts/setup.sh
```

如果缺少 `git/cmake/g++/curl/tar`，脚本会提示对应的 Ubuntu 安装命令。`bash scripts/setup.sh --no-build` 只检查并生成环境文件 `.deps/env.sh`，不执行编译。

可选环境变量：

- `UNITREE_SDK2_PATH`：Unitree C++ SDK 路径，默认查找 `~/code/unitree_sdk2`、`~/unitree_sdk2`、`.deps/unitree_sdk2`，并递归搜索 `$HOME/code` 下最多 9 层的 `unitree_sdk2`。也可以显式指定，例如：

  ```bash
  UNITREE_SDK2_PATH=$HOME/code/policy_deploy_0612/library/robot_shared/library/unitree_sdk2 \
    bash scripts/setup.sh
  ```
- `MUJOCO_PREFIX`：MuJoCo 安装路径，默认查找 `.deps/mujoco`、`~/miniconda3/envs/g1wbc` 和系统目录。

后续增量构建直接执行 `bash scripts/build.sh`，会自动加载 `.deps/env.sh`。同一构建还会生成独立 tick 记录器 `build/g1_dds_tick_recorder`。

## G1 在线运行

```bash
build/g1_leg_odometry \
  --net eth0 \
  --output results/example_01.csv \
  --process-rate 0 \
  --web-ui 0.0.0.0:8080
```

- `--net` 按实际网卡修改。
- `--process-rate 0` 表示处理全部输入帧；设为 200 表示按 tick 均匀处理 200 Hz。
- `--web-ui 0.0.0.0:8080` 启动页面服务；面板显示基座位置、速度和轨迹总长度。页面流按 50 Hz 抽发，长轨迹按段批量绘制，避免点数过多卡顿。
- `--udp HOST[:PORT]` 开启 UDP 状态输出，默认关闭；`--udp-rate HZ` 设置最大发送频率，开启 UDP 但未指定时默认 100 Hz。
- Web UI 和 UDP 的状态编码、网络发送在独立输出线程中完成；估计线程只按输出频率做节流判断和状态入队，队列满时丢弃新输出状态，不会阻塞估计。
- 本机浏览器打开 `http://127.0.0.1:8080/`；从其他电脑访问时使用 G1 的 IP。
- 按一次 Ctrl+C，等待订阅、Web 服务和文件关闭。
- 结束时打印处理帧数、轨迹长度和水平/垂直首尾误差；离线回放打印相同指标。

输出严格沿用传入名称：

```text
results/example_01.csv       估计轨迹
results/raw_example_01.csv   全频原始关节和 IMU
```

原始文件固定按 `raw_ + 轨迹文件名` 生成，不提供额外命名参数。每次实验使用不同输出名，同名文件会覆盖。

## 离线回放与 Web 浏览

```bash
build/g1_leg_odometry \
  --input results/raw_example_01.csv \
  --output results/example_01_offline.csv \
  --process-rate 0 \
  --web-ui 0.0.0.0:8080 \
  --keep-open
```

回放结束后才打开浏览器也会收到完整历史轨迹。`--keep-open` 保持页面服务，按 Ctrl+C 退出。页面支持左键旋转、右键或 Shift+左键平移、滚轮缩放、重置视角和清除轨迹。重连时页面会用服务器历史重建轨迹，避免重复累加。

## UDP 状态输出

UDP 输出默认关闭。启用后，每个数据报是一个 UTF-8 JSON 对象，字段与 Web UI 的状态数据一致，包含 `path_length`。发送频率按轨迹状态时间控制，是最大频率；如果处理率低于该值，实际发送频率受处理率限制。Web UI 和 UDP 共用独立输出线程和有界队列，UDP 发送使用非阻塞 socket；输出慢时丢弃新状态，不向估计器施加背压。

```bash
build/g1_leg_odometry \
  --net eth0 \
  --output results/example_udp.csv \
  --process-rate 0 \
  --udp 192.168.1.20:9000 \
  --udp-rate 100
```

- `--udp HOST` 未写端口时使用默认端口 `9000`。
- `--udp` 未指定时不会创建 UDP socket；`--udp-rate` 不能单独使用。
- 离线回放同样支持 `--udp`，便于把历史原始数据转换为 UDP 流。
- 目标也可以是广播地址；发送端已开启 `SO_BROADCAST`。UDP 不保证到达，接收端应自行绑定目标端口。

## 测试

```bash
bash scripts/run_tests.sh
```

测试覆盖 SO3、接触速度修正、线性/旋转雅可比和静止站立。独立构建检查之外，还可直接运行：

```bash
build/g1_leg_odometry --self-test
```

## 主要文件

```text
include/leg_odometry/
├── odometry.hpp              # 估计器公共接口
├── io.hpp                    # CSV 与数据类型接口
├── udp_sender.hpp            # UDP 状态输出接口
└── web_ui_server.hpp         # Web 服务接口
src/
├── estimator.cpp             # 运动学、接触辅助 EKF 与自测
├── io.cpp                    # CSV 与 JSON
├── udp_sender.cpp            # UDP 状态输出
├── web_ui_server.cpp         # 原生 HTTP/SSE 服务
├── main.cpp                  # 在线/离线入口
└── dds_tick_recorder.cpp     # 独立 DDS 对照记录器
resources/
└── g1_kinematics.xml          # G1 双腿、IMU 与足端模型
web/
└── index.html                 # 3D 轨迹页面
scripts/
├── setup.sh                   # 环境检查、依赖安装与环境文件
├── build.sh                   # CMake 构建
└── run_tests.sh               # 构建与自测
```

滤波参数当前集中在 `src/estimator.cpp` 顶部。修改后重新构建。轨迹 CSV 包含位置、速度、姿态、IMU 零偏、接触、恢复、滑移、位置协方差和足端锚点；原始 CSV 包含 tick、29 关节 `q/dq`、关节力矩估计 `tau_est`、关节加速度 `ddq`、IMU、四元数和 `rpy`。旧版原始 CSV 缺少后三组字段时仍可回放。

## 精度评估与数据采集

当前 1000 Hz 闭环数据为 `results/mix_01`、`mix_02`、`walk_01`、`walk_02`、`walk_03`（各含轨迹 CSV 和 `raw_` 原始文件），起终点位置误差均不超过 `0.2 m`。对现有 raw 离线重放，当前默认参数下 5 段的水平首尾误差均值为 `0.518 m`（原先在线录制输出为 `0.658 m`）；更早的 1000 Hz 记录 `results/legacy/20261221_cpp_full_2` 由 `0.157 m` 降到 `0.036 m`。没有外部位置真值时，首尾闭合误差只能作为同输入下的相对指标。详细分析、参数取舍和后续数据采集建议见 [`docs/accuracy_review.md`](docs/accuracy_review.md)。

## 当前适用范围

- 接触辅助右不变 EKF，联合估计姿态、速度、位置、IMU 零偏和左右足端锚点。
- 左右脚相对高度接触估计、接触足速度观测和静止零速修正。
- 足底参考中心使用官方 G1 接触点中心 `(0.035, 0, -0.03) m`。
- 当前地面模型面向近似平地步行；台阶、坡道、跑跳和长时间腾空需要另外建模。
- 仅使用本体 IMU 与关节数据，长期误差仍会受到足部滑移、接触误判和运动学标定误差影响。
