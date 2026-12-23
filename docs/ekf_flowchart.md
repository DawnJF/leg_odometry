# 接触辅助 EKF 单帧流程

其中，图中的“EKF”对应 `src/estimator.cpp` 中的 `Filter`；`ContactEstimator` 是独立的接触概率与接触状态估计器。

```mermaid
flowchart TD
    A["本帧输入<br/>IMU + 关节 q/dq + tick"] --> B["EKF 预测<br/>Filter::predict<br/>更新内部 R、v、p、P"]
    B --> C["关节正运动学<br/>MuJoCo 计算 h(q) 和 J(q)"]
    C --> D["计算 v_rel、脚世界速度估计、相对高度<br/>其中脚世界速度使用 EKF 当前的 v 和 R"]
    D --> E["ContactEstimator::update<br/>输入高度和足端速度<br/>输出接触概率、接触标志"]
    E --> F{"某只脚是否接触？"}
    F -- "否" --> G["不对这只脚施加支撑约束"]
    F -- "是" --> H["EKF 位置观测更新<br/>updateContact<br/>残差 = 运动学位置 − 锚点预测位置"]
    H --> I{"接触概率是否 ≥ 0.8？"}
    I -- "否" --> K["跳过支撑脚零速度修正"]
    I -- "是" --> J["EKF 速度观测更新<br/>updateContactVelocity<br/>h(x̂) = v + R×v_rel<br/>残差 = 0 − h(x̂)"]
    J --> L["计算 K = f(P,R,H)<br/>Δx = K × 残差<br/>修改 EKF 内部状态并更新 P"]
    G --> M["组装输出 State"]
    K --> M
    L --> M
    M --> N["保存 EKF 内部状态<br/>进入下一帧"]
    N --> B
```

## 一句话理解

先由 EKF 做 IMU 预测，再由 `ContactEstimator` 判断哪只脚接触，最后由 EKF 利用接触约束修正自己的内部状态。接触判断、位置观测更新和速度观测更新都发生在同一个 `EstimatorImpl::update()` 调用中。
