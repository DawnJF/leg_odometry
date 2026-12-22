#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "leg_odometry/io.hpp"

namespace leg_odometry {
namespace {
std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    for (char c : line) {
        if (c == ',') {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(c);
        }
    }
    fields.push_back(field);
    return fields;
}

struct RawReaderImpl {
public:
    explicit RawReaderImpl(const std::string& path) : stream(path) {
        if (!stream) throw std::runtime_error("cannot open " + path);
        std::string header;
        std::getline(stream, header);
        const auto names = split(header);
        for (size_t i = 0; i < names.size(); ++i) index[names[i]] = i;
    }

    bool read(Sample& sample) {
        std::string line;
        if (!std::getline(stream, line)) return false;
        const auto f = split(line);
        auto get = [&](const std::string& name) { return std::stod(f[index.at(name)]); };
        auto getOptional = [&](const std::string& name, double fallback) {
            const auto it = index.find(name);
            return it == index.end() ? fallback : std::stod(f[it->second]);
        };
        sample.stamp = get("stamp");
        sample.tick = static_cast<int64_t>(get("tick"));
        for (int i = 0; i < 29; ++i) {
            sample.q[i] = get("q_" + std::to_string(i));
            sample.dq[i] = get("dq_" + std::to_string(i));
        }
        for (int i = 0; i < 29; ++i) {
            sample.tau[i] = getOptional("tau_est_" + std::to_string(i), 0.0);
            sample.ddq[i] = getOptional("ddq_" + std::to_string(i), 0.0);
        }
        for (int i = 0; i < 3; ++i) {
            sample.gyro[i] = get("gyro_" + std::to_string(i));
            sample.acc[i] = get("acc_" + std::to_string(i));
            sample.rpy[i] = getOptional("rpy_" + std::to_string(i), 0.0);
        }
        for (int i = 0; i < 4; ++i) sample.quat[i] = get("quat_" + std::to_string(i));
        return true;
    }

private:
    std::ifstream stream;
    std::unordered_map<std::string, size_t> index;
};

struct StateWriterImpl {
public:
    explicit StateWriterImpl(const std::string& path) : stream(path) {
        if (!stream) throw std::runtime_error("cannot open " + path);
        stream << "stamp,x,y,z,qw,qx,qy,qz,vx,vy,vz,gyro_bias_x,gyro_bias_y,gyro_bias_z,";
        stream << "acc_bias_x,acc_bias_y,acc_bias_z,left_contact,right_contact,left_contact_probability,right_contact_probability,";
        stream << "left_contact_recovery,right_contact_recovery,left_slip_probability,right_slip_probability,";
        stream << "position_std_x,position_std_y,position_std_z,left_nis,right_nis,";
        stream << "left_foot_x,left_foot_y,left_foot_z,right_foot_x,right_foot_y,right_foot_z\n";
    }

    void write(const State& state) {
        stream << std::setprecision(17) << state.stamp << std::setprecision(10);
        for (double v : {state.position.x(), state.position.y(), state.position.z(), state.quat[0], state.quat[1], state.quat[2], state.quat[3],
                         state.velocity.x(), state.velocity.y(), state.velocity.z()}) stream << ',' << v;
        for (int i = 0; i < 3; ++i) stream << ',' << state.gyro_bias[i];
        for (int i = 0; i < 3; ++i) stream << ',' << state.acc_bias[i];
        stream << ',' << state.contact[0] << ',' << state.contact[1];
        stream << ',' << state.contact_probability[0] << ',' << state.contact_probability[1];
        stream << ',' << state.recovery[0] << ',' << state.recovery[1];
        stream << ',' << state.slip[0] << ',' << state.slip[1];
        for (int i = 0; i < 3; ++i) stream << ',' << state.position_std[i];
        stream << ',' << state.nis[0] << ',' << state.nis[1];
        for (int foot = 0; foot < 2; ++foot) for (int i = 0; i < 3; ++i) stream << ',' << state.feet[foot][i];
        stream << '\n';
        if (++frames % 100 == 0) stream.flush();
    }

    uint64_t frames = 0;

private:
    std::ofstream stream;
};



}

void writeRawHeader(std::ofstream& raw) {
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

void writeRaw(std::ofstream& raw, const Sample& sample) {
    raw << std::setprecision(17) << sample.stamp << ',' << sample.tick << std::setprecision(10);
    for (double v : sample.q) raw << ',' << v;
    for (double v : sample.dq) raw << ',' << v;
    for (int i = 0; i < 3; ++i) raw << ',' << sample.gyro[i];
    for (int i = 0; i < 3; ++i) raw << ',' << sample.acc[i];
    for (int i = 0; i < 4; ++i) raw << ',' << sample.quat[i];
    for (double value : sample.tau) raw << ',' << value;
    for (double value : sample.ddq) raw << ',' << value;
    for (int i = 0; i < 3; ++i) raw << ',' << sample.rpy[i];
    raw << ",nan,nan\n";
}

std::string statePayload(const State& state) {
    std::ostringstream json;
    json << std::setprecision(10) << "{\"stamp\":" << state.stamp
         << ",\"path_length\":" << state.path_length << ",\"position\":[";
    json << state.position.x() << ',' << state.position.y() << ',' << state.position.z() << "],\"velocity\":[";
    json << state.velocity.x() << ',' << state.velocity.y() << ',' << state.velocity.z() << "],\"quat\":[";
    for (int i = 0; i < 4; ++i) json << state.quat[i] << (i == 3 ? "" : ",");
    json << "],\"contact\":[" << (state.contact[0] ? "true" : "false") << ','
         << (state.contact[1] ? "true" : "false") << "],\"contact_probability\":[";
    json << state.contact_probability[0] << ',' << state.contact_probability[1]
         << "],\"slip_probability\":[" << state.slip[0] << ',' << state.slip[1]
         << "],\"foot_position\":[[";
    for (int i = 0; i < 3; ++i) json << state.feet[0][i] << (i == 2 ? "" : ",");
    json << "],[";
    for (int i = 0; i < 3; ++i) json << state.feet[1][i] << (i == 2 ? "" : ",");
    json << "]],\"position_std\":[" << state.position_std.x() << ',' << state.position_std.y() << ','
         << state.position_std.z() << "]}";
    return json.str();
}

std::string stateJson(const State& state) {
    return "data: " + statePayload(state) + "\n\n";
}


struct RawReader::Impl : RawReaderImpl {
    explicit Impl(const std::string& path) : RawReaderImpl(path) {}
};
RawReader::RawReader(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
RawReader::~RawReader() = default;
bool RawReader::read(Sample& sample) { return impl_->read(sample); }

struct StateWriter::Impl : StateWriterImpl {
    explicit Impl(const std::string& path) : StateWriterImpl(path) {}
};
StateWriter::StateWriter(const std::string& path) : impl_(std::make_unique<Impl>(path)) {}
StateWriter::~StateWriter() = default;
void StateWriter::write(const State& state) {
    impl_->write(state);
    frames = impl_->frames;
}

}
