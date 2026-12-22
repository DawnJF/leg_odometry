#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include <unitree/dds_wrapper/common/crc.h>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include "leg_odometry/io.hpp"
#include "leg_odometry/odometry.hpp"
#include "leg_odometry/udp_sender.hpp"
#include "leg_odometry/web_ui_server.hpp"

using namespace leg_odometry;
using V3 = Eigen::Vector3d;

namespace {
std::atomic<bool> running{true};
void stop(int) { running.store(false); }

constexpr double WEB_UI_STREAM_RATE_HZ = 50.0;

class RateGate {
public:
    explicit RateGate(double rate_hz) : period_(rate_hz > 0.0 ? 1.0 / rate_hz : 0.0) {}

    bool accept(double stamp) {
        if (period_ <= 0.0) return true;
        if (stamp + 1e-12 < last_ + period_) return false;
        last_ = stamp;
        return true;
    }

    bool due(double stamp) const {
        return period_ <= 0.0 || stamp > last_ + 1e-12;
    }

    void mark(double stamp) { last_ = stamp; }

private:
    double period_;
    double last_ = -1e100;
};

class AsyncOutput {
public:
    AsyncOutput(WebUiServer* web_ui, double web_ui_rate, UdpSender* udp, double udp_rate)
        : web_ui_(web_ui), udp_(udp),
          web_gate_(web_ui ? web_ui_rate : 0.0), udp_gate_(udp ? udp_rate : 0.0) {
        if (web_ui_ || udp_) worker_ = std::thread(&AsyncOutput::run, this);
    }

    ~AsyncOutput() { close(); }
    AsyncOutput(const AsyncOutput&) = delete;
    AsyncOutput& operator=(const AsyncOutput&) = delete;

    void submit(const State& state) {
        if (!worker_.joinable()) return;
        const bool web = web_ui_ && web_gate_.accept(state.stamp);
        const bool udp = udp_ && udp_gate_.accept(state.stamp);
        if (!web && !udp) return;
        enqueue({state, web, udp});
    }

    void submitFinal(const State& state) {
        if (!worker_.joinable()) return;
        const bool web = web_ui_ && web_gate_.due(state.stamp);
        const bool udp = udp_ && udp_gate_.due(state.stamp);
        if (!web && !udp) return;
        if (web) web_gate_.mark(state.stamp);
        if (udp) udp_gate_.mark(state.stamp);
        enqueue({state, web, udp});
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!worker_.joinable()) return;
            closing_ = true;
        }
        condition_.notify_all();
        worker_.join();
        if (dropped_ > 0) std::cerr << "output: dropped " << dropped_ << " queued states" << std::endl;
    }

private:
    struct Item {
        State state;
        bool web = false;
        bool udp = false;
    };

    void enqueue(Item item) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (queue_.size() >= MAX_QUEUE) {
            ++dropped_;
            return;
        }
        queue_.push_back(std::move(item));
        condition_.notify_one();
    }

    void run() {
        for (;;) {
            Item item;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                condition_.wait(lock, [&] { return closing_ || !queue_.empty(); });
                if (queue_.empty() && closing_) return;
                item = std::move(queue_.front());
                queue_.pop_front();
            }
            if (item.web && web_ui_) web_ui_->broadcast(stateJson(item.state));
            if (item.udp && udp_) udp_->send(statePayload(item.state));
        }
    }

    static constexpr size_t MAX_QUEUE = 8192;
    WebUiServer* web_ui_;
    UdpSender* udp_;
    RateGate web_gate_;
    RateGate udp_gate_;
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::deque<Item> queue_;
    bool closing_ = false;
    uint64_t dropped_ = 0;
};

int runOffline(const std::string& input, const std::string& output, const std::string& model, double rate,
               AsyncOutput* async_output) {
    RawReader reader(input);
    StateWriter writer(output);
    Estimator estimator(model);
    TickDecimator decimator(rate);
    Sample sample;
    V3 first = V3::Zero();
    V3 last = V3::Zero();
    double path = 0.0;
    bool have_previous = false;
    V3 previous = V3::Zero();
    double first_stamp = 0.0;
    double last_stamp = 0.0;
    std::optional<int64_t> previous_tick;
    State last_state;
    bool have_state = false;
    const auto started = std::chrono::steady_clock::now();
    while (reader.read(sample)) {
        if (sample.tick == previous_tick) continue;
        previous_tick = sample.tick;
        if (!decimator.accept(sample.tick)) continue;
        State state = estimator.update(sample);
        if (!have_previous) {
            first = state.position;
            first_stamp = state.stamp;
        } else {
            path += (state.position - previous).norm();
        }
        previous = last = state.position;
        last_stamp = state.stamp;
        have_previous = true;
        state.path_length = path;
        writer.write(state);
        if (async_output) async_output->submit(state);
        last_state = state;
        have_state = true;
    }
    if (async_output && have_state) async_output->submitFinal(last_state);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::cout << std::setprecision(10) << "frames=" << writer.frames << " duration_s=" << last_stamp - first_stamp
              << " distance_m=" << path << " endpoint_horizontal_m=" << (last - first).head<2>().norm()
              << " endpoint_vertical_m=" << (last - first).z()
              << " total_seconds=" << elapsed << " frames_per_second=" << writer.frames / elapsed << std::endl;
    return 0;
}

int runOnline(const std::string& network, int domain, const std::string& topic, const std::string& output,
              const std::string& raw_output, const std::string& model, double rate,
              AsyncOutput* async_output) {
    StateWriter writer(output);
    std::ofstream raw(raw_output);
    writeRawHeader(raw);
    Estimator estimator(model);
    TickDecimator decimator(rate);
    std::optional<int64_t> previous_tick;
    uint64_t raw_frames = 0;
    V3 first = V3::Zero();
    V3 last = V3::Zero();
    V3 previous = V3::Zero();
    double path = 0.0;
    bool have_previous = false;
    double first_stamp = 0.0;
    double last_stamp = 0.0;
    State last_state;
    bool have_state = false;
    const auto started = std::chrono::steady_clock::now();
    unitree::robot::ChannelFactory::Instance()->Init(domain, network);
    unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_> subscriber(topic);
    subscriber.InitChannel([&](const void* message) {
        const auto* msg = static_cast<const unitree_hg::msg::dds_::LowState_*>(message);
        if (msg->crc() != crc32_core(
                reinterpret_cast<uint32_t*>(const_cast<unitree_hg::msg::dds_::LowState_*>(msg)),
                (sizeof(unitree_hg::msg::dds_::LowState_) >> 2) - 1)) return;
        Sample sample;
        sample.stamp = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        sample.tick = msg->tick();
        for (int i = 0; i < 29; ++i) {
            sample.q[i] = msg->motor_state()[i].q();
            sample.dq[i] = msg->motor_state()[i].dq();
            sample.tau[i] = msg->motor_state()[i].tau_est();
            sample.ddq[i] = msg->motor_state()[i].ddq();
        }
        for (int i = 0; i < 3; ++i) {
            sample.gyro[i] = msg->imu_state().gyroscope()[i];
            sample.acc[i] = msg->imu_state().accelerometer()[i];
            sample.rpy[i] = msg->imu_state().rpy()[i];
        }
        for (int i = 0; i < 4; ++i) sample.quat[i] = msg->imu_state().quaternion()[i];
        writeRaw(raw, sample);
        if (++raw_frames % 100 == 0) raw.flush();
        if (sample.tick == previous_tick) return;
        previous_tick = sample.tick;
        if (!decimator.accept(sample.tick)) return;
        State state = estimator.update(sample);
        if (!have_previous) {
            first = state.position;
            first_stamp = state.stamp;
        } else {
            path += (state.position - previous).norm();
        }
        previous = last = state.position;
        last_stamp = state.stamp;
        have_previous = true;
        state.path_length = path;
        writer.write(state);
        if (async_output) async_output->submit(state);
        last_state = state;
        have_state = true;
        if (writer.frames % 500 == 0) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            std::cout << "cpp_odometry rate=" << writer.frames / elapsed << " Hz p=" << state.position.transpose() << std::endl;
        }
    }, 0);
    while (running.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    subscriber.CloseChannel();
    if (async_output && have_state) async_output->submitFinal(last_state);
    raw.flush();
    if (writer.frames > 0) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::cout << std::setprecision(10) << "frames=" << writer.frames << " raw_frames=" << raw_frames
                  << " duration_s=" << last_stamp - first_stamp << " distance_m=" << path
                  << " endpoint_horizontal_m=" << (last - first).head<2>().norm()
                  << " endpoint_vertical_m=" << (last - first).z()
                  << " total_seconds=" << elapsed << " frames_per_second=" << writer.frames / elapsed << std::endl;
    }
    return 0;
}

}

int main(int argc, char** argv) {
    std::string input, output, raw_output, network, topic = "rt/lowstate";
    std::string model = "resources/g1_kinematics.xml";
    int domain = 0;
    double rate = 0.0;
    bool keep_open = false;
    bool self_test = false;
    std::string web_ui_address;
    std::string udp_address;
    double udp_rate = 0.0;
    bool udp_rate_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--self-test") {
            self_test = true;
            continue;
        }
        if (arg == "--keep-open") {
            keep_open = true;
            continue;
        }
        if (i + 1 >= argc) {
            std::cerr << "missing value for " << arg << '\n';
            return 2;
        }
        const std::string value = argv[++i];
        if (arg == "--input") input = value;
        else if (arg == "--output") output = value;
        else if (arg == "--model") model = value;
        else if (arg == "--net") network = value;
        else if (arg == "--topic") topic = value;
        else if (arg == "--domain") domain = std::stoi(value);
        else if (arg == "--process-rate") rate = std::stod(value);
        else if (arg == "--web-ui") web_ui_address = value;
        else if (arg == "--udp") udp_address = value;
        else if (arg == "--udp-rate") {
            udp_rate = std::stod(value);
            udp_rate_set = true;
        }
        else {
            std::cerr << "unknown argument " << arg << '\n';
            return 2;
        }
    }
    if (self_test) {
        try {
            return runSelfTest(model);
        } catch (const std::exception& error) {
            std::cerr << "self-test: " << error.what() << '\n';
            return 1;
        }
    }
    if (!udp_address.empty()) {
        if (!udp_rate_set) udp_rate = 100.0;
        if (udp_rate <= 0.0) {
            std::cerr << "--udp-rate must be positive\n";
            return 2;
        }
    } else if (udp_rate_set) {
        std::cerr << "--udp-rate requires --udp HOST[:PORT]\n";
        return 2;
    }
    if (output.empty() || (input.empty() && network.empty())) {
        std::cerr << "offline: --input RAW --output CSV [--process-rate HZ] [--web-ui HOST:PORT] "
                     "[--udp HOST[:PORT] --udp-rate HZ]\n"
                  << "online: --net IF --output CSV [--process-rate HZ] [--web-ui HOST:PORT] "
                     "[--udp HOST[:PORT] --udp-rate HZ]\n";
        return 2;
    }
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    try {
        for (const auto& path : {output, raw_output}) {
            const std::filesystem::path parent = std::filesystem::path(path).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
        }
        std::unique_ptr<WebUiServer> web_ui;
        if (!web_ui_address.empty()) {
            std::string host = web_ui_address;
            int port = 8080;
            const size_t colon = web_ui_address.rfind(':');
            if (colon != std::string::npos) {
                host = web_ui_address.substr(0, colon);
                port = std::stoi(web_ui_address.substr(colon + 1));
            }
            web_ui = std::make_unique<WebUiServer>(host, port, "web/index.html");
            std::cout << "web_ui=" << web_ui->url() << std::endl;
        }
        std::unique_ptr<UdpSender> udp;
        if (!udp_address.empty()) {
            std::string host = udp_address;
            int port = 9000;
            const size_t colon = udp_address.rfind(':');
            if (colon != std::string::npos) {
                host = udp_address.substr(0, colon);
                port = std::stoi(udp_address.substr(colon + 1));
            }
            if (host.empty()) throw std::runtime_error("empty UDP destination host");
            udp = std::make_unique<UdpSender>(host, port);
            std::cout << "udp=" << udp->target() << " rate=" << udp_rate << " Hz" << std::endl;
        }
        std::unique_ptr<AsyncOutput> async_output;
        if (web_ui || udp) {
            async_output = std::make_unique<AsyncOutput>(
                web_ui.get(), web_ui ? WEB_UI_STREAM_RATE_HZ : 0.0,
                udp.get(), udp ? udp_rate : 0.0);
        }
        if (!input.empty()) {
            const int result = runOffline(input, output, model, rate, async_output.get());
            if (async_output) {
                async_output->close();
                async_output.reset();
            }
            if (keep_open && web_ui) {
                std::cout << "offline replay complete; press Ctrl+C to close Web UI" << std::endl;
                while (running.load()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            web_ui.reset();
            return result;
        }
        const std::filesystem::path path(output);
        raw_output = (path.parent_path() / ("raw_" + path.filename().string())).string();
        std::cout << "output=" << output << " raw_output=" << raw_output << std::endl;
        const int result = runOnline(network, domain, topic, output, raw_output, model, rate, async_output.get());
        if (async_output) {
            async_output->close();
            async_output.reset();
        }
        web_ui.reset();
        return result;
    } catch (const std::exception& error) {
        std::cerr << "cpp_odometry: " << error.what() << '\n';
        return 1;
    }
}
