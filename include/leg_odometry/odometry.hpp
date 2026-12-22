#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <Eigen/Dense>

namespace leg_odometry {

struct Sample {
    double stamp = 0.0;
    int64_t tick = 0;
    std::array<double, 29> q{};
    std::array<double, 29> dq{};
    std::array<double, 29> tau{};
    std::array<double, 29> ddq{};
    Eigen::Vector3d gyro = Eigen::Vector3d::Zero();
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    Eigen::Vector4d quat = Eigen::Vector4d(1.0, 0.0, 0.0, 0.0);
    Eigen::Vector3d rpy = Eigen::Vector3d::Zero();
};

struct State {
    double stamp = 0.0;
    double path_length = 0.0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    Eigen::Vector4d quat = Eigen::Vector4d(1.0, 0.0, 0.0, 0.0);
    Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
    Eigen::Vector3d acc_bias = Eigen::Vector3d::Zero();
    std::array<bool, 2> contact{true, true};
    std::array<double, 2> contact_probability{0.95, 0.95};
    std::array<bool, 2> recovery{false, false};
    std::array<double, 2> slip{0.0, 0.0};
    std::array<Eigen::Vector3d, 2> feet{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    Eigen::Vector3d position_std = Eigen::Vector3d::Constant(0.02);
    std::array<double, 2> nis{0.0, 0.0};
};

class Estimator {
public:
    explicit Estimator(const std::string& model_path);
    ~Estimator();
    Estimator(const Estimator&) = delete;
    Estimator& operator=(const Estimator&) = delete;
    Estimator(Estimator&&) noexcept;
    Estimator& operator=(Estimator&&) noexcept;
    State update(const Sample& sample);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int runSelfTest(const std::string& model_path);

}
