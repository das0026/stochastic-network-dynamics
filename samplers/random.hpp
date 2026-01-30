#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#ifndef DSFMT_DO_NOT_USE_OLD_NAMES
#define DSFMT_DO_NOT_USE_OLD_NAMES
#endif

#ifndef DSFMT_MEXP
#define DSFMT_MEXP 19937
#endif

#include "SFMT/dSFMT/dSFMT.h"

namespace detail {
struct ThreadRngState {
    dsfmt_t engine{};
    bool initialized{false};
};

inline thread_local ThreadRngState g_rng_state{};

inline dsfmt_t& rng_state() {
    if (!g_rng_state.initialized) {
        dsfmt_init_gen_rand(&g_rng_state.engine, 42u);
        g_rng_state.initialized = true;
    }
    return g_rng_state.engine;
}
} // namespace detail

// Lightweight wrapper around dSFMT with thread-local state so concurrent loops
// can draw randomness without synchronization.
class Random {
public:
    static void seed(std::uint32_t value) {
        dsfmt_init_gen_rand(&detail::rng_state(), value);
        detail::g_rng_state.initialized = true;
    }

    static double uniform_close_open() {
        // Generates doubles in [0, 1), matching the expectation for alias tables.
        return dsfmt_genrand_close_open(&detail::rng_state());
    }

    static double uniform_open_open() {
        // Generates doubles in (0, 1); occasionally useful for acceptance tests.
        return dsfmt_genrand_open_open(&detail::rng_state());
    }

    static std::uint32_t uniform_uint32() {
        return dsfmt_genrand_uint32(&detail::rng_state());
    }

    static std::uint64_t uniform_uint64() {
        // Combine two 32-bit outputs; dSFMT guarantees high-quality lower bits.
        const std::uint64_t high = static_cast<std::uint64_t>(uniform_uint32());
        const std::uint64_t low = static_cast<std::uint64_t>(uniform_uint32());
        return (high << 32) | low;
    }

    static std::size_t uniform_index(std::size_t bound) {
        if (bound == 0) {
            return 0;
        }

        if (bound <= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            // dSFMT already yields 53-bit precision doubles, so scaling keeps
            // bias negligible for 32-bit bounds.
            const double draw = uniform_close_open();
            const double scaled = draw * static_cast<double>(bound);
            return static_cast<std::size_t>(scaled);
        }

        // Rejection sampling on 64-bit integers preserves uniformity when the
        // bound exceeds 32-bit range.
        const std::uint64_t limit = static_cast<std::uint64_t>(bound);
        const std::uint64_t threshold = (std::numeric_limits<std::uint64_t>::max() / limit) * limit;
        std::uint64_t value = 0;
        do {
            value = uniform_uint64();
        } while (value >= threshold);
        return static_cast<std::size_t>(value % limit);
    }
};
