#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/dds_wrapper/common/crc.h>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace {
std::atomic<bool> running{true};

void stop(int) {
    running.store(false);
}
}

int main(int argc, char** argv) {
    std::string network;
    std::string topic = "rt/lowstate";
    std::string output;
    std::string raw_output;
    int domain = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) {
            std::cerr << "missing value for " << arg << '\n';
            return 2;
        }
        const std::string value = argv[++i];
        if (arg == "--net") network = value;
        else if (arg == "--topic") topic = value;
        else if (arg == "--output") output = value;
        else if (arg == "--raw-output") raw_output = value;
        else if (arg == "--domain") domain = std::stoi(value);
        else {
            std::cerr << "unknown argument: " << arg << '\n';
            return 2;
        }
    }
    if (network.empty() || output.empty()) {
        std::cerr << "usage: dds_tick_recorder --net INTERFACE --output CSV [--domain 0] [--topic rt/lowstate]\n";
        return 2;
    }

    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    std::ofstream stream(output, std::ios::trunc);
    if (!stream) {
        std::cerr << "cannot open " << output << '\n';
        return 1;
    }
    stream << "stamp_ns,tick\n";
    std::ofstream raw;
    if (!raw_output.empty()) {
        raw.open(raw_output, std::ios::trunc);
        if (!raw) {
            std::cerr << "cannot open " << raw_output << '\n';
            return 1;
        }
        raw << std::setprecision(10);
        raw << "stamp,tick";
        for (int i = 0; i < 29; ++i) raw << ",q_" << i;
        for (int i = 0; i < 29; ++i) raw << ",dq_" << i;
        for (int i = 0; i < 3; ++i) raw << ",gyro_" << i;
        for (int i = 0; i < 3; ++i) raw << ",acc_" << i;
        for (int i = 0; i < 4; ++i) raw << ",quat_" << i;
        for (int i = 0; i < 29; ++i) raw << ",tau_est_" << i;
        for (int i = 0; i < 29; ++i) raw << ",ddq_" << i;
        for (int i = 0; i < 3; ++i) raw << ",rpy_" << i;
        raw << ",contact_0,contact_1\n";
    }
    uint64_t frames = 0;
    uint64_t crc_errors = 0;
    const auto started = std::chrono::steady_clock::now();
    try {
        unitree::robot::ChannelFactory::Instance()->Init(domain, network);
        unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_> subscriber(topic);
        subscriber.InitChannel([&](const void* message) {
            const auto* state = static_cast<const unitree_hg::msg::dds_::LowState_*>(message);
            const auto now = std::chrono::steady_clock::now().time_since_epoch();
            const auto stamp = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
            stream << stamp << ',' << state->tick() << '\n';
            if (raw.is_open()) {
                const bool valid = state->crc() == crc32_core(
                    reinterpret_cast<uint32_t*>(const_cast<unitree_hg::msg::dds_::LowState_*>(state)),
                    (sizeof(unitree_hg::msg::dds_::LowState_) >> 2) - 1);
                if (!valid) {
                    ++crc_errors;
                } else {
                    raw << std::setprecision(17)
                        << std::chrono::duration<double>(now).count() << ',' << state->tick()
                        << std::setprecision(10);
                    for (int i = 0; i < 29; ++i) raw << ',' << state->motor_state()[i].q();
                    for (int i = 0; i < 29; ++i) raw << ',' << state->motor_state()[i].dq();
                    for (float value : state->imu_state().gyroscope()) raw << ',' << value;
                    for (float value : state->imu_state().accelerometer()) raw << ',' << value;
                    for (float value : state->imu_state().quaternion()) raw << ',' << value;
                    for (int i = 0; i < 29; ++i) raw << ',' << state->motor_state()[i].tau_est();
                    for (int i = 0; i < 29; ++i) raw << ',' << state->motor_state()[i].ddq();
                    for (float value : state->imu_state().rpy()) raw << ',' << value;
                    raw << ",nan,nan\n";
                }
            }
            ++frames;
            if (frames % 500 == 0) {
                stream.flush();
                raw.flush();
                const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                std::cout << "reference_rate=" << (frames / elapsed) << " Hz frames=" << frames << std::endl;
            }
        }, 0);
        while (running.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        subscriber.CloseChannel();
    } catch (const std::exception& error) {
        std::cerr << "reference recorder: " << error.what() << '\n';
        return 1;
    }
    stream.flush();
    raw.flush();
    std::cout << "reference_frames=" << frames << " crc_errors=" << crc_errors
              << " output=" << output << std::endl;
    return 0;
}
