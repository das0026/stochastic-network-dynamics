#pragma once

#include <cerrno>
#include <cmath>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace worker_cpu {

inline double seconds() {
#if defined(CLOCK_THREAD_CPUTIME_ID)
    timespec reading{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &reading) != 0) {
        throw std::system_error(errno, std::generic_category(), "Cannot read worker thread CPU time");
    }
    return static_cast<double>(reading.tv_sec) + static_cast<double>(reading.tv_nsec) * 1e-9;
#else
    throw std::runtime_error("CPU timing requires CLOCK_THREAD_CPUTIME_ID");
#endif
}

inline double read(bool enabled) {
    return enabled ? seconds() : 0.0;
}

inline bool parse_enabled(std::string_view value) {
    if (value == "1") return true;
    if (value == "0") return false;
    throw std::invalid_argument("--cpu-timing must be 0 or 1");
}

struct Statistics {
    double mean{0.0};
    double stddev{0.0};
};

inline Statistics statistics(const std::vector<double>& values) {
    if (values.empty()) return {};
    if (std::isnan(values.front())) {
        for (double value : values) {
            if (!std::isnan(value)) {
                throw std::invalid_argument("Mixed enabled/disabled CPU timing records");
            }
        }
        const double missing = std::numeric_limits<double>::quiet_NaN();
        return {missing, missing};
    }
    double sum = 0.0;
    for (double value : values) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::invalid_argument("Invalid worker CPU timing value");
        }
        sum += value;
    }
    const double average = sum / static_cast<double>(values.size());
    double squares = 0.0;
    for (double value : values) {
        const double difference = value - average;
        squares += difference * difference;
    }
    return {average, std::sqrt(squares / static_cast<double>(values.size()))};
}

}
