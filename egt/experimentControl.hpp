#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>

namespace egt {

inline std::uint64_t stream_seed(std::uint64_t seed) {
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ull;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebull;
    return seed ^ (seed >> 31);
}

inline std::uint64_t dynamics_seed(std::uint64_t simulation_seed) {
    return stream_seed(simulation_seed + 0x9e3779b97f4a7c15ull);
}

inline const char* rng_protocol(const std::string& mode) {
    return mode == "legacy" ? "egt_legacy_backend_stream_v1" : "egt_independent_streams_v1";
}

class RandomStream {
public:
    explicit RandomStream(std::uint64_t seed) : engine_(seed) {}

    double uniform_close_open() {
        return std::generate_canonical<double, 53>(engine_);
    }

    std::size_t uniform_index(std::size_t bound) {
        return bound == 0 ? 0 : std::uniform_int_distribution<std::size_t>(0, bound - 1)(engine_);
    }

private:
    std::mt19937_64 engine_;
};

class Fingerprint {
public:
    void add(std::uint64_t value) {
        for (std::size_t byte = 0; byte < 8; ++byte) {
            value_ = (value_ ^ (value & 0xffu)) * 1099511628211ull;
            value >>= 8;
        }
    }

    void add_double(double value) {
        std::uint64_t bits;
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        add(bits);
    }

    std::string str() const {
        std::ostringstream output;
        output << std::hex << std::setfill('0') << std::setw(16) << value_;
        return output.str();
    }

private:
    std::uint64_t value_{14695981039346656037ull};
};

inline constexpr std::array<const char*, 8> kWorkloadFields{
    "sample_calls", "sampler_update_calls", "sampler_build_calls", "rate_refreshes",
    "rate_changes", "strategy_changes", "invariant_checks", "event_clock_reads"};

struct Workload {
    std::uint64_t sample_calls{0};
    std::uint64_t sampler_update_calls{0};
    std::uint64_t sampler_build_calls{0};
    std::uint64_t rate_refreshes{0};
    std::uint64_t rate_changes{0};
    std::uint64_t strategy_changes{0};
    std::uint64_t invariant_checks{0};
    std::uint64_t event_clock_reads{0};

    std::array<std::uint64_t, kWorkloadFields.size()> values() const {
        return {sample_calls, sampler_update_calls, sampler_build_calls, rate_refreshes,
                rate_changes, strategy_changes, invariant_checks, event_clock_reads};
    }
};

}
