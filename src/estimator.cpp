#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <Eigen/Geometry>
#include <mujoco/mujoco.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "leg_odometry/odometry.hpp"

using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using M21 = Eigen::Matrix<double, 21, 21>;
using H3 = Eigen::Matrix<double, 3, 21>;
using J3 = Eigen::Matrix<double, 3, 12>;
using DynamicJac = Eigen::Matrix<double, 3, Eigen::Dynamic, Eigen::RowMajor>;

namespace leg_odometry {
namespace {
constexpr int THETA = 0;
constexpr int VELOCITY = 3;
constexpr int POSITION = 6;
constexpr int GYRO_BIAS = 9;
constexpr int ACC_BIAS = 12;
constexpr int FOOT_L = 15;
constexpr int FOOT_R = 18;
constexpr double GRAVITY = 9.81;
constexpr double GYRO_NOISE = 0.008;
constexpr double ACC_NOISE = 0.30;
constexpr double GYRO_BIAS_NOISE = 0.0005;
constexpr double ACC_BIAS_NOISE = 0.008;
constexpr double JOINT_NOISE = 0.0015;
constexpr double CONTACT_NOISE = 0.006;
// The encoder-derived stance-foot velocity is noisier in the field than the
// kinematic model alone suggests; this value was validated on the 1000 Hz runs.
constexpr double CONTACT_VELOCITY_NOISE = 0.11;
constexpr double CONTACT_VELOCITY_EVIDENCE_HZ = 25.0;
constexpr double CONTACT_VELOCITY_NIS_GATE = 16.27;
constexpr double ORIENTATION_NOISE = 0.08;
constexpr double INITIAL_ORIENTATION_STD = 0.03;
constexpr double INITIAL_VELOCITY_STD = 0.10;
constexpr double INITIAL_POSITION_STD = 0.02;
constexpr double INITIAL_GYRO_BIAS_STD = 0.03;
constexpr double INITIAL_ACC_BIAS_STD = 0.20;
constexpr double INITIAL_FOOT_STD = 0.01;
constexpr double TOUCHDOWN_FOOT_STD = 0.02;
constexpr double TOUCHDOWN_FOOT_Z_STD = 0.005;
constexpr double ANGULAR_ACCEL_TAU = 0.03;
constexpr double MAX_PREDICT_DT = 0.01;
constexpr double CONTACT_ON = 0.72;
constexpr double CONTACT_OFF = 0.28;
constexpr double CONTACT_STANCE_TIME = 0.65;
constexpr double CONTACT_SWING_TIME = 0.42;
constexpr double CONTACT_HEIGHT_SIGMA = 0.018;
constexpr double CONTACT_SWING_HEIGHT = 0.075;
constexpr double CONTACT_SWING_HEIGHT_SIGMA = 0.045;
constexpr double CONTACT_SPEED_SIGMA = 0.075;
constexpr double CONTACT_SWING_SPEED = 0.45;
constexpr double CONTACT_SWING_SPEED_SIGMA = 0.30;
constexpr double CONTACT_EVIDENCE_HZ = 25.0;
constexpr double CONTACT_SPEED_EVIDENCE = 0.15;
constexpr double CONTACT_MIN_STANCE = 0.12;
constexpr double CONTACT_MIN_SWING = 0.08;
constexpr double MAX_SWING_TIME = 0.90;
constexpr double MAX_AIRBORNE_TIME = 0.08;
constexpr double SLIP_SPEED_THRESHOLD = 0.09;
constexpr double SLIP_NOISE_GAIN = 24.0;
constexpr double SLIP_ANGULAR_THRESHOLD = 0.35;
constexpr double NIS_GATE = 100.0;
constexpr double MAX_NOISE_INFLATION = 10.0;
constexpr double STATIONARY_VELOCITY_NOISE = 0.02;
constexpr double STATIONARY_GYRO_THRESHOLD = 0.035;
constexpr double STATIONARY_JOINT_THRESHOLD = 0.08;
constexpr double STATIONARY_HOLD_TIME = 0.25;

M3 skew(const V3& v) {
    M3 result;
    result << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
    return result;
}

M3 expSO3(const V3& v) {
    const double angle = v.norm();
    if (angle < 1e-10) return M3::Identity() + skew(v);
    return Eigen::AngleAxisd(angle, v / angle).toRotationMatrix();
}

V3 logSO3(const M3& r) {
    Eigen::AngleAxisd aa(r);
    if (std::abs(aa.angle()) < 1e-10) return V3::Zero();
    return aa.axis() * aa.angle();
}

M3 quatToRot(const Eigen::Vector4d& q) {
    return Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
}

Eigen::Vector4d rotToQuat(const M3& r) {
    Eigen::Quaterniond q(r);
    q.normalize();
    return Eigen::Vector4d(q.w(), q.x(), q.y(), q.z());
}

M3 rotationBetween(const V3& from, const V3& to) {
    return Eigen::Quaterniond::FromTwoVectors(from, to).toRotationMatrix();
}

double normalLogPdf(double value, double mean, double sigma) {
    return -0.5 * std::pow((value - mean) / sigma, 2) - std::log(sigma);
}

struct Frame {
    V3 position = V3::Zero();
    J3 jacobian = J3::Zero();
    M3 rotation = M3::Identity();
    J3 rotational_jacobian = J3::Zero();
};

struct Diagnostics {
    double nis = 0.0;
    double inflation = 1.0;
};

class Filter {
public:
    M3 rotation = M3::Identity();
    V3 velocity = V3::Zero();
    V3 position = V3::Zero();
    V3 gyro_bias = V3::Zero();
    V3 acc_bias = V3::Zero();
    std::array<V3, 2> feet{V3::Zero(), V3::Zero()};
    M21 covariance = M21::Identity();

    void initialize(const M3& r, const V3& p, const V3& ba, const std::array<V3, 2>& d) {
        rotation = r;
        position = p;
        velocity.setZero();
        gyro_bias.setZero();
        acc_bias = ba;
        feet = d;
        covariance.setZero();
        covariance.diagonal().segment<3>(THETA).setConstant(INITIAL_ORIENTATION_STD * INITIAL_ORIENTATION_STD);
        covariance.diagonal().segment<3>(VELOCITY).setConstant(INITIAL_VELOCITY_STD * INITIAL_VELOCITY_STD);
        covariance.diagonal().segment<3>(POSITION).setConstant(INITIAL_POSITION_STD * INITIAL_POSITION_STD);
        covariance.diagonal().segment<3>(GYRO_BIAS).setConstant(INITIAL_GYRO_BIAS_STD * INITIAL_GYRO_BIAS_STD);
        covariance.diagonal().segment<3>(ACC_BIAS).setConstant(INITIAL_ACC_BIAS_STD * INITIAL_ACC_BIAS_STD);
        covariance.diagonal().segment<6>(FOOT_L).setConstant(INITIAL_FOOT_STD * INITIAL_FOOT_STD);
    }

    void resetFoot(int i, const V3& p) {
        const int block = i == 0 ? FOOT_L : FOOT_R;
        feet[i] = p;
        covariance.middleRows<3>(block).setZero();
        covariance.middleCols<3>(block).setZero();
        covariance.block<3, 3>(block, block) = M3::Identity() * TOUCHDOWN_FOOT_STD * TOUCHDOWN_FOOT_STD;
        // The floor is planar: a newly planted foot is known to be at the ground height.
        // Keeping its vertical prior tight stops the position/anchor z gauge from drifting.
        covariance(block + 2, block + 2) = TOUCHDOWN_FOOT_Z_STD * TOUCHDOWN_FOOT_Z_STD;
    }

    void predict(const V3& gyro, const V3& acc, double dt) {
        const M3 r = rotation;
        const V3 omega = gyro - gyro_bias;
        const V3 force = acc - acc_bias;
        const V3 world_acc = r * force + V3(0.0, 0.0, -GRAVITY);
        position += velocity * dt + 0.5 * world_acc * dt * dt;
        velocity += world_acc * dt;
        rotation = r * expSO3(omega * dt);
        M21 f = M21::Identity();
        // Right-invariant (body-frame) orientation error: R = R_hat exp(dtheta).
        f.block<3, 3>(THETA, THETA) = expSO3(-omega * dt);
        f.block<3, 3>(THETA, GYRO_BIAS) = -M3::Identity() * dt;
        f.block<3, 3>(VELOCITY, THETA) = -r * skew(force) * dt;
        f.block<3, 3>(VELOCITY, ACC_BIAS) = -r * dt;
        f.block<3, 3>(POSITION, VELOCITY) = M3::Identity() * dt;
        f.block<3, 3>(POSITION, THETA) = 0.5 * f.block<3, 3>(VELOCITY, THETA) * dt;
        f.block<3, 3>(POSITION, ACC_BIAS) = 0.5 * f.block<3, 3>(VELOCITY, ACC_BIAS) * dt;
        M21 q = M21::Zero();
        q.block<3, 3>(THETA, THETA) = M3::Identity() * GYRO_NOISE * GYRO_NOISE * dt;
        q.block<3, 3>(VELOCITY, VELOCITY) = M3::Identity() * ACC_NOISE * ACC_NOISE * dt;
        q.block<3, 3>(POSITION, POSITION) = M3::Identity() * ACC_NOISE * ACC_NOISE * std::pow(dt, 3) / 3.0;
        q.block<3, 3>(POSITION, VELOCITY) = M3::Identity() * ACC_NOISE * ACC_NOISE * 0.5 * dt * dt;
        q.block<3, 3>(VELOCITY, POSITION) = q.block<3, 3>(POSITION, VELOCITY);
        q.block<3, 3>(GYRO_BIAS, GYRO_BIAS) = M3::Identity() * GYRO_BIAS_NOISE * GYRO_BIAS_NOISE * dt;
        q.block<3, 3>(ACC_BIAS, ACC_BIAS) = M3::Identity() * ACC_BIAS_NOISE * ACC_BIAS_NOISE * dt;
        covariance = f * covariance * f.transpose() + q;
        covariance = 0.5 * (covariance + covariance.transpose());
    }

    void updateOrientation(const M3& measured) {
        H3 h = H3::Zero();
        h.block<3, 3>(0, THETA) = M3::Identity();
        update(h, logSO3(rotation.transpose() * measured), M3::Identity() * ORIENTATION_NOISE * ORIENTATION_NOISE);
    }

    Diagnostics updateContact(int i, const V3& h_relative, const J3& jacobian,
                              double probability, double speed, double angular_speed) {
        Diagnostics diagnostics;
        if (probability < 0.02) return diagnostics;
        const int foot = i == 0 ? FOOT_L : FOOT_R;
        H3 h = H3::Zero();
        h.block<3, 3>(0, THETA) = skew(h_relative);
        h.block<3, 3>(0, POSITION) = -rotation.transpose();
        h.block<3, 3>(0, foot) = rotation.transpose();
        const V3 predicted = rotation.transpose() * (feet[i] - position);
        const V3 innovation = h_relative - predicted;
        const M3 joint_cov = jacobian * (Eigen::Matrix<double, 12, 12>::Identity() * JOINT_NOISE * JOINT_NOISE) * jacobian.transpose();
        const double excess_speed = std::max(0.0, speed - SLIP_SPEED_THRESHOLD);
        const double excess_angular = std::max(0.0, angular_speed - SLIP_ANGULAR_THRESHOLD);
        const double inflation = 1.0 + SLIP_NOISE_GAIN * excess_speed;
        const M3 base_noise = joint_cov + M3::Identity() * CONTACT_NOISE * CONTACT_NOISE * inflation / std::max(probability, 0.05);
        M3 s = h * covariance * h.transpose() + base_noise;
        const double nis = innovation.dot(s.ldlt().solve(innovation));
        const double robust = std::min(MAX_NOISE_INFLATION, std::max(1.0, nis / NIS_GATE));
        diagnostics.nis = nis;
        diagnostics.inflation = robust * inflation;
        update(h, innovation, base_noise * robust);
        return diagnostics;
    }

    void updateContactVelocity(const V3& relative_velocity, double probability, double dt) {
        if (probability < 0.8) return;
        H3 h = H3::Zero();
        const V3 rotated_velocity = rotation * relative_velocity;
        h.block<3, 3>(0, THETA) = -rotation * skew(relative_velocity);
        h.block<3, 3>(0, VELOCITY) = M3::Identity();
        const V3 innovation = -(velocity + rotated_velocity);
        const double evidence = std::min(1.0, dt * CONTACT_VELOCITY_EVIDENCE_HZ);
        const M3 noise = M3::Identity() * CONTACT_VELOCITY_NOISE * CONTACT_VELOCITY_NOISE /
            std::max(evidence, 1e-3) / std::max(probability, 0.05);
        const M3 s = h * covariance * h.transpose() + noise;
        const double nis = innovation.dot(s.ldlt().solve(innovation));
        const double robust = std::min(MAX_NOISE_INFLATION, std::max(1.0, nis / CONTACT_VELOCITY_NIS_GATE));
        update(h, innovation, noise * robust);
    }

    void updateZeroVelocity(double dt) {
        H3 h = H3::Zero();
        h.block<3, 3>(0, VELOCITY) = M3::Identity();
        const double evidence = std::min(1.0, dt * CONTACT_VELOCITY_EVIDENCE_HZ);
        const M3 noise = M3::Identity() * STATIONARY_VELOCITY_NOISE * STATIONARY_VELOCITY_NOISE /
            std::max(evidence, 1e-3);
        update(h, -velocity, noise);
    }

private:
    void update(const H3& h, const V3& innovation, const M3& noise) {
        const M21 p = covariance;
        const Eigen::Matrix<double, 21, 3> ph_t = p * h.transpose();
        const M3 s = h * ph_t + noise;
        const Eigen::Matrix<double, 21, 3> gain = s.ldlt().solve(ph_t.transpose()).transpose();
        const Eigen::Matrix<double, 21, 1> delta = gain * innovation;
        rotation = rotation * expSO3(delta.segment<3>(THETA));
        velocity += delta.segment<3>(VELOCITY);
        position += delta.segment<3>(POSITION);
        gyro_bias += delta.segment<3>(GYRO_BIAS);
        acc_bias += delta.segment<3>(ACC_BIAS);
        feet[0] += delta.segment<3>(FOOT_L);
        feet[1] += delta.segment<3>(FOOT_R);
        const M21 a = M21::Identity() - gain * h;
        covariance = a * p * a.transpose() + gain * noise * gain.transpose();
        covariance = 0.5 * (covariance + covariance.transpose());
    }
};

class ContactEstimator {
public:
    std::array<double, 2> probability{0.95, 0.95};
    std::array<bool, 2> contact{true, true};
    std::array<bool, 2> rising{false, false};
    std::array<bool, 2> recovery{false, false};

    void reset() {
        probability = {0.95, 0.95};
        contact = {true, true};
        since_contact = {0.0, 0.0};
        since_transition = {0.0, 0.0};
        since_any_contact = 0.0;
        recovery = {false, false};
    }

    void update(double dt, const std::array<double, 2>& height, const std::array<double, 2>& speed) {
        for (int i = 0; i < 2; ++i) {
            since_contact[i] += dt;
            since_transition[i] += dt;
            recovery[i] = false;
            rising[i] = false;
        }
        since_any_contact += dt;
        const double leave = 1.0 - std::exp(-dt / CONTACT_STANCE_TIME);
        const double arrive = 1.0 - std::exp(-dt / CONTACT_SWING_TIME);
        const double evidence_scale = std::min(1.0, dt * CONTACT_EVIDENCE_HZ);
        for (int i = 0; i < 2; ++i) {
            double prior = probability[i] * (1.0 - leave) + (1.0 - probability[i]) * arrive;
            prior = std::clamp(prior, 1e-9, 1.0 - 1e-9);
            double log_c = normalLogPdf(height[i], 0.0, CONTACT_HEIGHT_SIGMA) +
                CONTACT_SPEED_EVIDENCE * normalLogPdf(speed[i], 0.0, CONTACT_SPEED_SIGMA);
            double log_s = normalLogPdf(height[i], CONTACT_SWING_HEIGHT, CONTACT_SWING_HEIGHT_SIGMA) +
                CONTACT_SPEED_EVIDENCE * normalLogPdf(speed[i], CONTACT_SWING_SPEED, CONTACT_SWING_SPEED_SIGMA);
            double log_odds = std::log(prior / (1.0 - prior)) + evidence_scale * std::clamp(log_c - log_s, -40.0, 40.0);
            probability[i] = 1.0 / (1.0 + std::exp(-std::clamp(log_odds, -50.0, 50.0)));
            recovery[i] = since_contact[i] >= MAX_SWING_TIME;
        }
        if (since_any_contact >= MAX_AIRBORNE_TIME) {
            std::vector<int> candidates;
            for (int i = 0; i < 2; ++i) if (!contact[i]) candidates.push_back(i);
            if (!candidates.empty()) {
                int best = candidates[0];
                if (candidates.size() == 2 && height[candidates[1]] < height[best]) best = candidates[1];
                recovery[best] = true;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (recovery[i]) probability[i] = 1.0;
            rising[i] = !contact[i] && probability[i] >= CONTACT_ON &&
                (since_transition[i] >= CONTACT_MIN_SWING || recovery[i]);
            const bool falling = contact[i] && probability[i] <= CONTACT_OFF && since_transition[i] >= CONTACT_MIN_STANCE;
            if (rising[i]) contact[i] = true;
            if (falling) contact[i] = false;
            if (rising[i] || falling) since_transition[i] = 0.0;
            if (contact[i]) since_contact[i] = 0.0;
        }
        if (contact[0] || contact[1]) since_any_contact = 0.0;
    }

private:
    std::array<double, 2> since_contact{0.0, 0.0};
    std::array<double, 2> since_transition{0.0, 0.0};
    double since_any_contact = 0.0;
};

class Kinematics {
public:
    explicit Kinematics(const std::string& path) {
        char error[1024] = "";
        model = mj_loadXML(path.c_str(), nullptr, error, sizeof(error));
        if (!model) throw std::runtime_error(error);
        data = mj_makeData(model);
        data->qpos[0] = data->qpos[1] = data->qpos[2] = 0.0;
        data->qpos[3] = 1.0;
        data->qpos[4] = data->qpos[5] = data->qpos[6] = 0.0;
        const std::array<std::string, 12> names{
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_pitch_joint",
            "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
            "right_hip_yaw_joint", "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"};
        for (int i = 0; i < 12; ++i) {
            const int joint = mj_name2id(model, mjOBJ_JOINT, names[i].c_str());
            if (joint < 0) throw std::runtime_error("missing joint " + names[i]);
            leg_qpos[i] = model->jnt_qposadr[joint];
            leg_dof[i] = model->jnt_dofadr[joint];
        }
        sites[0] = mj_name2id(model, mjOBJ_SITE, "left_foot");
        sites[1] = mj_name2id(model, mjOBJ_SITE, "right_foot");
        imu_site = mj_name2id(model, mjOBJ_SITE, "imu_in_pelvis");
        mj_kinematics(model, data);
        imu_offset = V3(data->site_xpos[3 * imu_site], data->site_xpos[3 * imu_site + 1], data->site_xpos[3 * imu_site + 2]);
        imu_rotation = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(data->site_xmat + 9 * imu_site);
        jac[0].resize(3, model->nv);
        jac[1].resize(3, model->nv);
        jacr[0].resize(3, model->nv);
        jacr[1].resize(3, model->nv);
    }

    ~Kinematics() {
        mj_deleteData(data);
        mj_deleteModel(model);
    }

    std::array<Frame, 2> update(const std::array<double, 29>& q) {
        for (int i = 0; i < 12; ++i) data->qpos[leg_qpos[i]] = q[i];
        mj_kinematics(model, data);
        mj_comPos(model, data);
        std::array<Frame, 2> frames;
        for (int i = 0; i < 2; ++i) {
            jac[i].setZero();
            jacr[i].setZero();
            mj_jacSite(model, data, jac[i].data(), jacr[i].data(), sites[i]);
            frames[i].position = V3(data->site_xpos[3 * sites[i]], data->site_xpos[3 * sites[i] + 1], data->site_xpos[3 * sites[i] + 2]);
            frames[i].rotation = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(data->site_xmat + 9 * sites[i]);
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 12; ++col) {
                    frames[i].jacobian(row, col) = jac[i](row, leg_dof[col]);
                    frames[i].rotational_jacobian(row, col) = jacr[i](row, leg_dof[col]);
                }
            }
        }
        return frames;
    }

    std::pair<V3, V3> imuToBase(const V3& gyro, const V3& acc) const {
        return {imu_rotation * gyro, imu_rotation * acc};
    }

    M3 baseRotation(const Eigen::Vector4d& quat) const {
        return quatToRot(quat) * imu_rotation.transpose();
    }

    V3 imu_offset = V3::Zero();

private:
    mjModel* model = nullptr;
    mjData* data = nullptr;
    std::array<int, 12> leg_qpos{};
    std::array<int, 12> leg_dof{};
    std::array<int, 2> sites{};
    int imu_site = 0;
    M3 imu_rotation = M3::Identity();
    std::array<DynamicJac, 2> jac;
    std::array<DynamicJac, 2> jacr;
};

class EstimatorImpl {
public:
    explicit EstimatorImpl(const std::string& model) : kinematics(model) {}

    State update(const Sample& sample) {
        if (!initialized) return reset(sample);
        const double stamp = sample.tick * 0.001;
        const double dt = stamp - this->stamp;
        if (dt <= 0.0) throw std::runtime_error("non-increasing tick");
        const auto [omega, specific_force] = kinematics.imuToBase(sample.gyro, sample.acc);
        const V3 alpha_raw = (omega - previous_omega) / dt;
        const double blend = 1.0 - std::exp(-dt / ANGULAR_ACCEL_TAU);
        alpha += blend * (alpha_raw - alpha);
        const V3 lever = alpha.cross(kinematics.imu_offset) + omega.cross(omega.cross(kinematics.imu_offset));
        const V3 base_force = specific_force - lever;
        const int steps = std::max(1, static_cast<int>(std::ceil(dt / MAX_PREDICT_DT)));
        for (int i = 0; i < steps; ++i) filter.predict(omega, base_force, dt / steps);
        previous_omega = omega;
        this->stamp = stamp;
        filter.updateOrientation(kinematics.baseRotation(sample.quat));
        const auto frames = kinematics.update(sample.q);
        std::array<double, 2> foot_speed{};
        std::array<double, 2> angular_speed{};
        std::array<double, 2> relative_z{};
        std::array<V3, 2> foot_world;
        std::array<V3, 2> relative_velocity;
        for (int i = 0; i < 2; ++i) {
            foot_world[i] = filter.position + filter.rotation * frames[i].position;
            relative_z[i] = filter.rotation.row(2) * frames[i].position;
            Eigen::Matrix<double, 6, 1> leg_dq;
            for (int j = 0; j < 6; ++j) leg_dq[j] = sample.dq[6 * i + j];
            relative_velocity[i] = frames[i].jacobian.block<3, 6>(0, 6 * i) * leg_dq;
            const V3 foot_omega = omega + frames[i].rotational_jacobian.block<3, 6>(0, 6 * i) * leg_dq;
            angular_speed[i] = foot_omega.norm();
            relative_velocity[i] += omega.cross(frames[i].position);
            foot_speed[i] = (filter.velocity + filter.rotation * relative_velocity[i]).norm();
        }
        const double lower = std::min(relative_z[0], relative_z[1]);
        const std::array<double, 2> height{relative_z[0] - lower, relative_z[1] - lower};
        contacts.update(dt, height, foot_speed);
        for (int i = 0; i < 2; ++i) {
            if (contacts.rising[i]) {
                foot_world[i].z() = ground[i];
                filter.resetFoot(i, foot_world[i]);
            }
            const auto diagnostics = filter.updateContact(i, frames[i].position, frames[i].jacobian,
                contacts.contact[i] ? contacts.probability[i] : 0.0, foot_speed[i], angular_speed[i]);
            filter.updateContactVelocity(relative_velocity[i], contacts.contact[i] ? contacts.probability[i] : 0.0, dt);
            nis[i] = diagnostics.nis;
            const double speed_score = std::clamp((foot_speed[i] - SLIP_SPEED_THRESHOLD) / (3.0 * SLIP_SPEED_THRESHOLD), 0.0, 1.0);
            const double nis_score = std::clamp((diagnostics.nis - NIS_GATE) / (5.0 * NIS_GATE), 0.0, 1.0);
            const double angular_score = std::clamp((angular_speed[i] - SLIP_ANGULAR_THRESHOLD) / (3.0 * SLIP_ANGULAR_THRESHOLD), 0.0, 1.0);
            slip[i] = contacts.contact[i] ? std::max({speed_score, nis_score, angular_score}) : 0.0;
        }
        double max_dq = 0.0;
        for (int i = 0; i < 12; ++i) max_dq = std::max(max_dq, std::abs(sample.dq[i]));
        const bool stationary = contacts.contact[0] && contacts.contact[1] &&
            omega.norm() < STATIONARY_GYRO_THRESHOLD && max_dq < STATIONARY_JOINT_THRESHOLD;
        stationary_time = stationary ? stationary_time + dt : 0.0;
        if (stationary_time >= STATIONARY_HOLD_TIME) filter.updateZeroVelocity(dt);
        return makeState();
    }

private:
    State reset(const Sample& sample) {
        contacts.reset();
        const auto frames = kinematics.update(sample.q);
        const auto [omega, specific_force] = kinematics.imuToBase(sample.gyro, sample.acc);
        const M3 rotation = kinematics.baseRotation(sample.quat);
        const V3 expected = -rotation.transpose() * V3(0.0, 0.0, -GRAVITY);
        const V3 acc_bias = specific_force - expected;
        const V3 mean = 0.5 * (frames[0].position + frames[1].position);
        const V3 position = -rotation * mean;
        std::array<V3, 2> feet{position + rotation * frames[0].position, position + rotation * frames[1].position};
        filter.initialize(rotation, position, acc_bias, feet);
        ground = {feet[0].z(), feet[1].z()};
        previous_omega = omega;
        alpha.setZero();
        stamp = sample.tick * 0.001;
        initialized = true;
        nis = {0.0, 0.0};
        slip = {0.0, 0.0};
        stationary_time = 0.0;
        return makeState();
    }

    State makeState() const {
        State state;
        state.stamp = stamp;
        state.position = filter.position;
        state.velocity = filter.velocity;
        state.quat = rotToQuat(filter.rotation);
        state.gyro_bias = filter.gyro_bias;
        state.acc_bias = filter.acc_bias;
        state.contact = contacts.contact;
        state.contact_probability = contacts.probability;
        state.recovery = contacts.recovery;
        state.slip = slip;
        state.feet = filter.feet;
        state.position_std = filter.covariance.diagonal().segment<3>(POSITION).cwiseMax(0.0).cwiseSqrt();
        state.nis = nis;
        return state;
    }

    Kinematics kinematics;
    Filter filter;
    ContactEstimator contacts;
    bool initialized = false;
    double stamp = 0.0;
    V3 previous_omega = V3::Zero();
    V3 alpha = V3::Zero();
    std::array<double, 2> ground{0.0, 0.0};
    std::array<double, 2> nis{0.0, 0.0};
    std::array<double, 2> slip{0.0, 0.0};
    double stationary_time = 0.0;
};

int selfTest(const std::string& model) {
    const V3 vector(0.1, -0.2, 0.3);
    if ((logSO3(expSO3(vector)) - vector).norm() > 1e-10) throw std::runtime_error("SO3 round trip failed");
    Filter filter;
    filter.initialize(M3::Identity(), V3::Zero(), V3::Zero(), {V3::Zero(), V3::Zero()});
    filter.velocity = V3(0.2, -0.1, 0.05);
    for (int i = 0; i < 200; ++i) filter.updateContactVelocity(V3::Zero(), 1.0, 0.01);
    if (filter.velocity.norm() > 0.01) throw std::runtime_error("contact velocity correction failed");
    Kinematics kinematics(model);
    std::array<double, 29> q{};
    for (int side : {0, 6}) {
        q[side] = -0.25;
        q[side + 3] = 0.52;
        q[side + 4] = -0.25;
    }
    const auto frames = kinematics.update(q);
    constexpr double epsilon = 1e-6;
    auto plus = q;
    auto minus = q;
    plus[3] += epsilon;
    minus[3] -= epsilon;
    const V3 numerical = (kinematics.update(plus)[0].position - kinematics.update(minus)[0].position) / (2.0 * epsilon);
    if ((numerical - frames[0].jacobian.col(3)).norm() > 2e-6) throw std::runtime_error("linear Jacobian failed");
    const V3 numerical_rotation = logSO3(kinematics.update(plus)[0].rotation * kinematics.update(minus)[0].rotation.transpose()) / (2.0 * epsilon);
    if ((numerical_rotation - frames[0].rotational_jacobian.col(3)).norm() > 2e-6) {
        throw std::runtime_error("rotational Jacobian failed");
    }
    EstimatorImpl estimator(model);
    Sample sample;
    sample.q = q;
    sample.acc = V3(0.0, 0.0, GRAVITY);
    const State initial = estimator.update(sample);
    State state = initial;
    for (int tick = 2; tick <= 1000; tick += 2) {
        sample.tick = tick;
        state = estimator.update(sample);
    }
    if ((state.position - initial.position).norm() > 1e-9 || state.velocity.norm() > 1e-9) {
        throw std::runtime_error("static standing drift");
    }
    std::cout << "C++ self-test passed: SO3, contact velocity, linear/rotational Jacobian, static standing\n";
    return 0;
}
}

struct Estimator::Impl {
    explicit Impl(const std::string& model) : estimator(model) {}
    EstimatorImpl estimator;
};

Estimator::Estimator(const std::string& model_path) : impl_(std::make_unique<Impl>(model_path)) {}
Estimator::~Estimator() = default;
Estimator::Estimator(Estimator&&) noexcept = default;
Estimator& Estimator::operator=(Estimator&&) noexcept = default;

State Estimator::update(const Sample& sample) {
    return impl_->estimator.update(sample);
}

int runSelfTest(const std::string& model_path) {
    return selfTest(model_path);
}

}
