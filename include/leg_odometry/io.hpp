#pragma once

#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <string>

#include "leg_odometry/odometry.hpp"

namespace leg_odometry {

class RawReader {
public:
    explicit RawReader(const std::string& path);
    ~RawReader();
    bool read(Sample& sample);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class StateWriter {
public:
    explicit StateWriter(const std::string& path);
    ~StateWriter();
    void write(const State& state);

    uint64_t frames = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class TickDecimator {
public:
    explicit TickDecimator(double rate) : period(rate > 0.0 ? 1000.0 / rate : 0.0) {}

    bool accept(int64_t tick) {
        if (period == 0.0) return true;
        if (last && tick < *last) next.reset();
        last = tick;
        if (!next || tick >= *next) {
            next = tick + period;
            return true;
        }
        return false;
    }

private:
    double period;
    std::optional<double> next;
    std::optional<int64_t> last;
};

std::string statePayload(const State& state);
std::string stateJson(const State& state);
void writeRawHeader(std::ofstream& raw);
void writeRaw(std::ofstream& raw, const Sample& sample);

}
