#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>

#include "samplers/random.hpp"

namespace voter {

inline constexpr const char* kRngProtocol = "independent_streams_v1";

inline std::uint64_t stream_seed(std::uint64_t run_seed, std::uint64_t domain) {
    std::uint64_t mixed = run_seed + 0x9e3779b97f4a7c15ull * domain;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ull;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebull;
    return mixed ^ (mixed >> 31);
}

struct StreamSeeds {
    explicit StreamSeeds(std::uint64_t run_seed)
        : weights(stream_seed(run_seed, 1)), opinions(stream_seed(run_seed, 2)),
          sampler(static_cast<std::uint32_t>(stream_seed(run_seed, 3))),
          selection(stream_seed(run_seed, 4)), dynamics(stream_seed(run_seed, 5)) {}

    std::uint64_t weights;
    std::uint64_t opinions;
    std::uint32_t sampler;
    std::uint64_t selection;
    std::uint64_t dynamics;
};

class RandomStream {
public:
    explicit RandomStream(std::uint64_t seed) {
        std::uint32_t keys[] = {static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)};
        dsfmt_init_by_array(&engine_, keys, 2);
    }

    double uniform_close_open() {
        return dsfmt_genrand_close_open(&engine_);
    }

    std::size_t uniform_index(std::size_t bound) {
        if (bound == 0) {
            return 0;
        }
        if (bound <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            return static_cast<std::size_t>(uniform_close_open() * static_cast<double>(bound));
        }
        const std::uint64_t limit = static_cast<std::uint64_t>(bound);
        const std::uint64_t threshold = (std::numeric_limits<std::uint64_t>::max() / limit) * limit;
        std::uint64_t value;
        do {
            const std::uint64_t high = dsfmt_genrand_uint32(&engine_);
            const std::uint64_t low = dsfmt_genrand_uint32(&engine_);
            value = (high << 32) | low;
        } while (value >= threshold);
        return static_cast<std::size_t>(value % limit);
    }

private:
    dsfmt_t engine_{};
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
        static_assert(sizeof(value) == sizeof(std::uint64_t));
        std::uint64_t bits;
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

}
