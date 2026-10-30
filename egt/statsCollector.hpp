#pragma once

#include <utility>
#include <vector>
#include <limits>

#include "commonStructure.h"
#include "experimentControl.hpp"

// Accumulates lightweight counters; keeps interface trivial for now.
class StatsCollector {
public:
    void reset() {
        stats_ = SimulationStats{};
        workload_ = egt::Workload{};
        stats_.rate_history.clear();
        stats_.strategy_fraction_history.clear();
        stats_.active_count_history.clear();
        stats_.strategy_histogram.clear();
        stats_.attempt_ratio_history.clear();
    }

    void record_attempt() {
        ++stats_.total_attempts;
    }

    void record_event() {
        // Eventually track additional metrics (e.g. sampler backend switches).
        ++stats_.total_events;
    }

    void record_step() {
        ++stats_.total_steps;
    }
    void record_time_advance(double delta) {
        stats_.simulated_time += delta;
    }

    void set_wall_clock(double seconds) {
        stats_.wall_clock_seconds = seconds;
    }

    void finalize_acceptance() {
        if (stats_.total_attempts > 0) {
            stats_.acceptance_rate = static_cast<double>(stats_.total_events) /
                                     static_cast<double>(stats_.total_attempts);
        } else {
            stats_.acceptance_rate = 0.0;
        }
    }

    void finalize_runtime() {
        stats_.runtime_seconds = stats_.sampling_time_seconds + stats_.update_time_seconds;
        stats_.cpu_total_time_seconds = stats_.cpu_sample_time_seconds + stats_.cpu_update_time_seconds;
    }

    void set_cpu_timing_enabled(bool enabled) {
        stats_.cpu_timing_enabled = enabled;
        if (!enabled) {
            stats_.cpu_sample_time_seconds = std::numeric_limits<double>::quiet_NaN();
            stats_.cpu_update_time_seconds = std::numeric_limits<double>::quiet_NaN();
        }
    }

    void set_event_timing_enabled(bool enabled) {
        if (!enabled) {
            stats_.sampling_time_seconds = std::numeric_limits<double>::quiet_NaN();
            stats_.update_time_seconds = std::numeric_limits<double>::quiet_NaN();
        }
    }

    egt::Workload& egt_workload() {
        return workload_;
    }

    const egt::Workload& egt_workload() const {
        return workload_;
    }

    void add_cpu_sampling_time(double seconds) {
        stats_.cpu_sample_time_seconds += seconds;
    }

    void set_cpu_loop_time(double seconds) {
        stats_.cpu_loop_time_seconds = seconds;
    }

    void add_cpu_update_time(double seconds) {
        stats_.cpu_update_time_seconds += seconds;
    }

    void record_rate(double rate) {
        stats_.rate_history.push_back(rate);
    }

    void record_strategy_fraction(double fraction) {
        stats_.strategy_fraction_history.push_back(fraction);
    }

    void record_active_count(std::size_t active_count) {
        stats_.active_count_history.push_back(active_count);
    }

    void record_attempt_ratio() {
        if (stats_.total_events == 0) {
            stats_.attempt_ratio_history.push_back(0.0);
        } else {
            stats_.attempt_ratio_history.push_back(static_cast<double>(stats_.total_attempts) /
                                                   static_cast<double>(stats_.total_events));
        }
    }

    void set_final_total_rate(double rate) {
        stats_.final_total_rate = rate;
    }

    void set_average_attempts(double value) {
        stats_.average_attempts = value;
    }

    void increment_alias_rebuilds() {
        ++stats_.alias_rebuilds;
    }

    void set_stable_detected(bool value) {
        stats_.stable_detected = value;
    }

    void set_strategy_histogram(const std::vector<std::size_t>& histogram) {
        stats_.strategy_histogram = histogram;
    }

    void set_stop_reason(StopReason reason) {
        stats_.stop_reason = reason;
    }

    void set_node_count(std::size_t count) {
        stats_.node_count = count;
    }

    void set_beta_effective(double beta) {
        stats_.beta_effective = beta;
    }

    void add_sampling_time(double seconds) {
        stats_.sampling_time_seconds += seconds;
    }

    void add_update_time(double seconds) {
        stats_.update_time_seconds += seconds;
    }

    const SimulationStats& snapshot() const {
        return stats_;
    }

private:
    SimulationStats stats_{};
    egt::Workload workload_{};
};
