#pragma once

#include <algorithm>
#include <cmath>

// Branchless helpers that are used across modules; intentionally header-only.
inline double clamp_value(double value, double lower, double upper) {
    return std::max(lower, std::min(value, upper));
}

inline double logistic(double x) {
    // Logistic function used by Fermi update rule.
    return 1.0 / (1.0 + std::exp(-x));
}

inline double safe_divide(double numerator, double denominator, double fallback = 0.0) {
    // Protect against near-zero denominators while keeping branch cost low.
    if (std::abs(denominator) < 1e-12) {
        return fallback;
    }
    return numerator / denominator;
}
