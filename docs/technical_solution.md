# G1 腿部里程计技术方案

## 1. 目标与输入输出

本项目只使用 Unitree G1 的本体传感器估计骨盆在世界系中的三维运动：

- IMU：姿态四元数、角速度、加速度；
- 29 个电机的关节位置 `q` 和速度 `dq`，其中前 12 个为左右腿；
- 可选左右脚接触概率，没有外部接触输入时由算法估计。

输出包括基座位置、速度、姿态、IMU 零偏、左右脚世界锚点、接触概率、滑移指标和位置协方差。估计器不读取 WBC、RL 策略或参考轨迹，因此估计结果与控制器类型解耦。

坐标约定为 `x` 向前、`y` 向左、`z` 向上，四元数使用 `wxyz`。初始世界系原点位于启动时左右脚 site 的平均位置，骨盆初始高度由腿部运动学恢复。姿态基准来自初始 IMU 四元数，所以它是相对导航坐标系，不是地理北向坐标系。

## 2. 总体结构

```text
G1 rt/lowstate
      │
      ├─ CRC、tick 去重、接收时间戳
      │
      ├─ G1 腿部正运动学 ── 足端位置 h(q)、雅可比 J(q)
      │
      ├─ IMU 外参与杆臂补偿
      │
      ├─ 接触概率估计 ── 左右脚相对高度、弱足速证据、时间去抖、超时恢复
      │
      ▼
接触辅助右不变 EKF
      ├─ IMU 传播：R、v、p
      ├─ 零偏估计：bg、ba
      ├─ 足端接触位置观测
      └─ 可选 IMU 姿态修正
      │
      ├─ 在线状态输出
      ├─ 估计 CSV ── 异步写入线程
      └─ 原始传感器 CSV ── 异步写入线程
```

主要代码：

| 模块 | 职责 |
| --- | --- |
| `src/leg_odometry/odometry.py` | 因果在线主流程 |
| `src/leg_odometry/filter.py` | 状态传播、接触观测、协方差更新 |
| `src/leg_odometry/contact.py` | 接触概率滤波与超时恢复 |
| `src/leg_odometry/kinematics.py` | G1 运动学、IMU 安装外参 |
| `src/leg_odometry/dds_runner.py` | DDS 订阅、异步记录、命令行入口 |
| `src/leg_odometry/trajectory_io.py` | 原始数据和轨迹文件格式 |
| `src/leg_odometry/offline.py` | 原始记录离线重放 |
| `src/leg_odometry/validation.py` | 带真值的运动学步行验证 |

## 3. G1 运动学与 IMU 模型

### 3.1 正运动学

内置 `resources/g1_kinematics.xml` 只包含骨盆、双腿、IMU 和足端 site，不加载网格或动力学仿真场景。MuJoCo 在这里仅作为运动学计算库。足端 site 使用官方 G1 模型四个足底接触点 `(x=-0.05/0.12, z=-0.03 m)` 的中心 `(0.035, 0, -0.03) m`，而不是踝关节中心，从而补偿脚掌俯仰和侧倾时踝点到支撑点的杆臂。

对左右脚 `i ∈ {L,R}`：

```text
h_i(q) = 足端 site 在骨盆系中的位置
J_i(q) = ∂h_i / ∂q_leg
```

足端相对骨盆的速度为：

```text
ḣ_i = J_i(q) dq_leg + ω_B × h_i
```

项目支持官方 29 关节数组或只包含 12 个腿关节的数组。29 维输入按 Unitree 官方顺序读取，前 12 维为：

```text
左髋 pitch/roll/yaw、左膝、左踝 pitch/roll
右髋 pitch/roll/yaw、右膝、右踝 pitch/roll
```

### 3.2 IMU 外参与杆臂补偿

IMU 不位于骨盆原点。模型给出骨盆到 IMU 的固定位置 `r_BI` 和旋转 `R_BI`。角速度先转换到骨盆坐标系，再补偿 IMU 点的离心和切向加速度：

```text
f_B = R_BI f_IMU − α_B × r_BI − ω_B × (ω_B × r_BI)
```

其中 `f` 是加速度计测得的比力。角加速度由陀螺差分并做因果一阶低通，默认时间常数为 30 ms。

IMU 四元数转换为骨盆姿态：

```text
R_WB = R_WI · R_BIᵀ
```

## 4. 接触辅助右不变 EKF

### 4.1 状态

滤波器联合估计：

```text
R_WB   基座姿态
v_W    世界系线速度
p_W    世界系位置
b_g    陀螺零偏
b_a    加速度计零偏
d_L    左脚世界位置锚点
d_R    右脚世界位置锚点
```

即姿态、速度、位置和两个足端地标组成 `SE₂₊₂(3)` 形式的状态，IMU 零偏作为附加状态联合递推。

### 4.2 IMU 传播

世界系重力向量：

```text
g = [0, 0, −9.81]ᵀ m/s²
```

连续运动模型为：

```text
Ṙ = R [ω_B − b_g]×
v̇ = R (f_B − b_a) + g
ṗ = v
```

离散位置使用二阶积分：

```text
pₖ₊₁ = pₖ + vₖ Δt + ½ aₖ Δt²
vₖ₊₁ = vₖ + aₖ Δt
Rₖ₊₁ = Rₖ Exp((ω_B − b_g)Δt)
```

陀螺和加速度计噪声、零偏随机游走进入过程协方差。位置传播保留加速度噪声对速度和位置的交叉协方差。

### 4.3 接触位置观测

脚 `i` 接触且足端参考点不滑动时：

```text
d_i = p_W + R_WB h_i(q)
```

滤波器以关节运动学得到的 `h_i` 为测量，修正位置、姿态、速度、IMU 零偏和足端锚点之间的误差。

采用世界系右不变姿态误差：

```text
R_true = Exp(δθ) R̂
```

其余状态使用加性误差。忽略零偏列时，单脚观测的线性化位置、姿态和锚点块为：

```text
Hθ = R̂ᵀ [R̂ h_i]×
Hp = −R̂ᵀ
Hd = +R̂ᵀ
```

观测噪声由编码器经足端雅可比投影得到，并叠加接触噪声：

```text
Σq = σ_joint² I
Rkin = J_i Σq J_iᵀ + σ_contact² I
```

落脚时重建该脚的世界锚点；摆动时停用该脚的位置观测。

### 4.4 接触速度与静止零速修正

高置信接触时，足端世界速度应接近零：

```text
v_W + R_WB (J_i dq_leg + ω_B × h_i) = 0
```

滤波器使用该三维速度观测直接修正基座速度。速度噪声按 `contact_velocity_evidence_hz` 做时间归一化，防止不同 DDS 帧率改变观测权重；速度 NIS 门限为 16.27，疑似滑移时只降低该速度观测的权重。

当双脚接触、角速度低于 0.035 rad/s、所有腿关节速度低于 0.08 rad/s 并持续 0.25 s 时，额外施加零速观测。这用于抑制站立阶段的残余速度漂移，不会在正常迈步中启用。

### 4.5 IMU 姿态修正

默认同时使用 G1 输出的姿态四元数：

```text
rθ = Log(R_measured R̂ᵀ)
Hθ = I
```

默认姿态观测标准差为 `orientation_noise = 0.08 rad`。设为 0 时，四元数只用于初始化，之后只使用陀螺、加速度和腿部运动学。

### 4.6 数值稳定性

每次更新使用 Joseph 形式：

```text
P⁺ = (I − KH)P(I − KH)ᵀ + K R Kᵀ
```

并对协方差强制对称化。该形式比直接写 `P⁺=(I−KH)P` 更能抑制浮点误差造成的非对称和非正定性。

## 5. 真实行走中的接触估计

### 5.1 左右脚相对高度证据

接触检测不使用 `p_W + R h_i` 的世界高度，因为该量会在估计漂移后形成正反馈；也不再把每脚的相对高度向一个快速自适应基准收敛，因为骨盆正常升降和误判接触会污染该基准。当前使用：

```text
ℓ_i = (R_WB h_i(q))_z
z_i = ℓ_i − min(ℓ_L, ℓ_R)
```

较低的脚高度证据为零，另一脚的高度反映相对抬脚量。骨盆上下运动同时作用于两脚，因此被该差值抵消。它仍依赖至少一脚接近地面的步行假设，不能识别长时间双脚腾空。

### 5.2 概率滤波与滞回

每脚具有接触和摆动两个状态。状态转移概率由期望支撑/摆动时间得到：

```text
P(contact → swing) = 1 − exp(−Δt / T_stance)
P(swing → contact) = 1 − exp(−Δt / T_swing)
```

高度和足速组成对数似然。足速仍具有辅助价值，但权重降为 `contact_speed_evidence = 0.15`，防止错误速度主导接触状态。

接触开关门限为：

```text
接触建立：probability ≥ 0.72，且已摆动至少 0.08 s
接触解除：probability ≤ 0.28，且已支撑至少 0.12 s
```

最短状态持续时间抑制了真机数据中大量仅持续数帧的接触抖动；超时恢复可以越过最短摆动时间，避免永久失去支撑。

### 5.3 超时恢复

针对步行设计两级恢复：

- 单脚连续摆动超过 `max_swing_time = 0.90 s`，强制重建该脚接触；
- 双脚连续腾空超过 `max_airborne_time = 0.08 s`，恢复相对高度更低的脚。

恢复事件写入 `left/right_contact_recovery`。外部接触输入具有更高优先级，自动恢复不会覆盖外部输入。

这些超时是步行假设，不适合直接用于跑跳或长时间腾空。此类场景应提供外部接触状态或重新配置时间参数。

### 5.4 平面地面约束

每次落脚时，足端锚点的竖直分量恢复到该脚的初始地面高度：

```text
d_i,z ← ground_i
```

水平分量仍由当前运动学估计得到。这防止落脚误差把地面高度逐步带偏。该约束要求地面近似平坦；台阶、坡道和明显不平地面需要扩展为地形高度估计。

## 6. 滑移与异常观测

足端世界速度为：

```text
v_foot_i = v_W + R_WB (J_i dq_leg + ω_B × h_i)
```

当接触足速度超过 `slip_speed_threshold = 0.09 m/s`，接触观测噪声按超额速度放大：

```text
inflation = 1 + 24 · max(0, ‖v_foot‖ − 0.09)
```

同时计算归一化新息平方 NIS：

```text
NIS = rᵀ S⁻¹ r
```

默认位置观测 NIS 门限为 100，只处理明显异常，最大放大倍数为 10；接触速度观测使用更严格的 16.27 门限。早期版本把位置 NIS 设为 16.27 并允许放大 100 倍，真机正常步行的大量模型误差导致接触约束被持续削弱，反而放大漂移。

当前模型约束的是足端参考点的三维位置，不包含脚掌姿态锚点。纯绕参考点的脚掌偏航通常不破坏位置锚点，但纯扭转滑移、绕脚尖/脚跟旋转和缓慢复合滑移仍可能造成误差。足端旋转雅可比、角速度滑移检测和姿态锚点是后续改进方向。

## 7. DDS 与文件记录

### 7.1 DDS 频率

程序直接订阅 `rt/lowstate`，IMU 和关节来自同一帧报文。每个 CRC 正确且 tick 不重复的报文触发一次估计，不主动降频或重采样。DDS 接收队列长度为 32，降低 Python 回调短时调度抖动造成的丢帧。

滤波时间使用 G1 `tick` 的 uint32 毫秒计数并处理回卷；主机 `perf_counter()` 只保留在原始 CSV 的 `stamp` 列，用于诊断接收延迟。这样积分和接触时间不再受 DDS 到达抖动及主机时钟漂移影响。丢帧仍会减少可用 IMU 和关节样本，因此新记录应检查实际接收率是否接近上游 500 Hz。

### 7.2 双文件

假设输出为 `results/test.csv`：

```text
results/test.csv       估计轨迹与诊断量
results/test_raw.csv   原始传感器记录
```

原始文件包含：

```text
stamp、tick
q_0 ... q_28
dq_0 ... dq_28
gyro_0 ... gyro_2
acc_0 ... acc_2
quat_0 ... quat_3
contact_0、contact_1
```

自动接触输入在原始文件中写为 `NaN`，离线读取时恢复为 `None`。原始文件可以直接传给离线入口。

### 7.3 异步 IO

DDS 回调只执行取时间戳、滤波和队列写入。单独线程负责两份 CSV 的格式化和磁盘 IO，避免普通磁盘抖动直接阻塞滤波。

- 队列上限：4096 个写入事件；
- 每 100 行 flush 一次；
- 队列持续满时明确报错，不静默丢帧；
- 停止时通过关闭锁停止新回调，排空队列后再关闭文件；
- 终端 `queue=` 可观察积压，正常应接近 0。

终端显示的 `update=` 是滤波计算耗时，不包含磁盘写入耗时。

## 8. 使用方法

### 8.1 安装与在线运行

```bash
cd ~/code/leg_odometry
bash setup_uv.sh
source .venv/bin/activate

g1-leg-odometry \
  --net eth0 \
  --config g1.toml \
  --output results/test.csv
```

启动时应保持机器人双脚静止站立。首帧用于确定初始姿态、足端基准和加速度计零偏，陀螺零偏随后由滤波器估计。

### 8.2 Python API

```python
from leg_odometry import LegOdometry, OdometryConfig, SensorSample

odom = LegOdometry(config=OdometryConfig.from_toml("g1.toml"))
state = odom.update(SensorSample(
    stamp=stamp,
    q=q,
    dq=dq,
    gyro=gyro,
    acc=acc,
    quat=quat,
    contact=None,
))
```

`contact=None` 表示自动估计；也可以传入 `[left, right]` 布尔值或 `[0,1]` 概率。

### 8.3 离线重放

```bash
g1-leg-odometry-offline \
  --input results/test_raw.csv \
  --output results/replayed.csv \
  --config g1.toml
```

也支持 NPZ，字段为 `stamp、q、dq、gyro、acc、quat、contact`。可选 `truth_position` 只用于计算离线误差，不进入滤波器。

需要回放后检查 3D 轨迹时：

```bash
g1-leg-odometry-offline \
  --input results/test_raw.csv \
  --output results/replayed.csv \
  --config g1.toml \
  --web-ui 0.0.0.0:8080 \
  --keep-open
```

本机浏览器打开 `http://127.0.0.1:8080/`。服务端会向回放结束后才连接的浏览器补发完整历史轨迹；按 Ctrl+C 停止。

## 9. 参数调整

默认参数在 `src/leg_odometry/resources/g1.toml`。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `gyro_noise` | 0.008 | 陀螺连续时间噪声密度 |
| `acc_noise` | 0.30 | 加速度计连续时间噪声密度，包含真机冲击和未建模运动 |
| `joint_noise` | 0.0015 rad | 关节位置噪声标准差 |
| `contact_noise` | 0.006 m | 基础接触位置噪声 |
| `contact_velocity_noise` | 0.06 m/s | 接触足速度观测基础噪声，0 关闭速度修正 |
| `contact_velocity_nis_gate` | 16.27 | 接触速度观测鲁棒门限 |
| `orientation_noise` | 0.08 rad | IMU 姿态修正噪声，0 关闭 |
| `contact_speed_evidence` | 0.15 | 足速在接触似然中的权重 |
| `contact_min_stance_time` | 0.12 s | 最短支撑状态持续时间 |
| `contact_min_swing_time` | 0.08 s | 最短摆动状态持续时间 |
| `max_swing_time` | 0.90 s | 单脚摆动恢复超时 |
| `max_airborne_time` | 0.08 s | 双脚腾空恢复超时 |
| `slip_speed_threshold` | 0.09 m/s | 足端滑移诊断和速度自适应起点 |
| `nis_gate` | 100 | 接触位置观测 NIS 异常门限 |
| `stationary_hold_time` | 0.25 s | 触发零速修正所需的静止持续时间 |
| `max_sensor_gap` | 0.50 s | 允许的最大传感器中断 |

真机调参应先使用静止记录估计 IMU 噪声与零偏，再分别进行直线行走、侧向行走和原地转身实验。不要仅通过缩小协方差让轨迹看起来更平滑，应同时检查 NIS、接触切换和外部真值误差。

## 10. 验证结果与边界

运动学仿真采用带真值的交替步行，滤波器只接收关节和 IMU。250 Hz、12 秒、四元数仅初始化的当前版本结果：

| 场景 | 位置 RMSE | 最终误差 |
| --- | ---: | ---: |
| 正常交替步行 | 约 20.7 mm | 约 42.7 mm |
| 注入左脚 5.5 cm 往复滑移 | 约 21.8 mm | 约 39.4 mm |

仿真包含编码器噪声、IMU 噪声和固定零偏的回归测试。第二轮四组真机原始记录使用相同代码和默认配置回放，水平首尾位移从 `(3.463, 5.294, 2.296, 8.611) m` 分别降为 `(0.407, 0.321, 1.685, 1.418) m`。其中若干段是近似闭环动作，这些数字用于同输入前后对比，不等于外部真值 RMSE。最终真机输出位于 `results/results_2/optimized/`。仿真结果用于验证算法一致性，不等于实机绝对精度。

真机原始数据重放中，修复后 96.4 秒记录的高度回到约 0.727 m，初始高度约 0.750 m，水平位置回到起点附近，协方差没有发散。但没有外部轨迹真值，因此只能确认稳定性改善，不能给出真实行走的位置 RMSE。

当前主要边界：

- 平地假设；
- 自动接触恢复面向步行，不面向跑跳；
- 长时间无接触时只能依赖 IMU；
- 足端旋转滑移尚未完整建模；
- 协方差收敛不代表外部绝对误差同样小；
- DDS 丢帧会减少有效传感器样本，需要在线检查接收率；
- 纯本体传感器没有全局位置/偏航观测，长时间闭环仍可能累积误差。

## 11. 参考方法

- Hartley 等，*Contact-Aided Invariant Extended Kalman Filtering for Legged Robot State Estimation*。
- Bloesch 等，*State Estimation for Legged Robots—Consistent Fusion of Leg Kinematics and IMU*。
- Unitree 官方 `unitree_sdk2_python` 与 `unitree_hg` LowState 接口。
- Unitree 官方 `unitree_mujoco` G1 模型，足底接触点用于确定足端参考中心。
