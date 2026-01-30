#pragma once

#include <chrono>

// Stopwatch-style helper for quick scope timing (double seconds).
class ScopeTimer {
public:
    using Clock = std::chrono::high_resolution_clock;

    void reset() {
        start_ = Clock::now();
    }

    double elapsed() const {
        auto now = Clock::now();
        std::chrono::duration<double> delta = now - start_;
        return delta.count();
    }

private:
    Clock::time_point start_{Clock::now()};
};
