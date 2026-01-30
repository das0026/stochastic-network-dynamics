#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

#include "../../samplingBaseline.hpp"

namespace ft_matias::detail {

// Utilities mirroring Rust weight.rs for doubles only (fixed-universe use).
struct WeightUtils {
    static constexpr double kZero = 0.0;
    // Use exponent to bucket weights; double exponent range ~ [-1022, 1023].
    static constexpr int kMinExp = std::numeric_limits<double>::min_exponent;
    static constexpr int kMaxExp = std::numeric_limits<double>::max_exponent;

    static bool is_zero(double w) {
        return w <= 0.0 || !std::isfinite(w);
    }

    static int range_index(double w) {
        if (is_zero(w)) return kMinExp; // bucket zero separately
        int exp = 0;
        std::frexp(w, &exp); // w = m * 2^(exp-1)
        return exp;
    }

    static double max_weight_of_range(int idx) {
        // Approximate max for exponent idx: ~ 2^idx
        return std::ldexp(1.0, idx);
    }

    static bool sample_ratio(std::mt19937_64& rng, double num, double den) {
        if (den <= 0.0) return false;
        std::uniform_real_distribution<double> dist(0.0, den);
        return dist(rng) < num;
    }
};

} // namespace ft_matias::detail
