#pragma once

#include <ostream>
#include <iomanip>
#include <string>

#include "argument.hpp"
#include "commonStructure.h"

class ResultWriter {
public:
    void bind_stream(std::ostream& output) {
        stream_ = &output;
    }

    void write_summary(const SimulationConfig& config, const SimulationStats& stats) {
        if (!stream_) {
            return;
        }
        const auto flags = stream_->flags();
        const auto prec = stream_->precision();
        (*stream_) << std::fixed << std::setprecision(6);
        (*stream_) << "output=" << config.output_path << '\n';
        auto agg_name = [](UtilityAggregation agg) {
            return agg == UtilityAggregation::Sum ? "sum" : "average";
        };
        auto transform_name = [](UtilityTransform t) {
            return t == UtilityTransform::Log1p ? "log1p" : "none";
        };
        auto sigma_name = [](SigmaRuleType type) {
            switch (type) {
                case SigmaRuleType::Linear: return "linear";
                case SigmaRuleType::Exp: return "exp";
                case SigmaRuleType::Rectifier: return "rectifier";
                default: return "fermi";
            }
        };
        auto beta_mode_name = [](BetaMode mode) {
            return mode == BetaMode::Auto ? "auto" : "fixed";
        };
        (*stream_) << "utility_aggregation=" << agg_name(config.utility_aggregation) << '\n';
        (*stream_) << "utility_transform=" << transform_name(config.utility_transform) << '\n';
        (*stream_) << "sigma_rule=" << sigma_name(config.sigma_rule) << '\n';
        (*stream_) << "beta_mode=" << beta_mode_name(config.beta_mode) << '\n';
        (*stream_) << "beta=" << stats.beta_effective << '\n';
        (*stream_) << "stable_window=" << config.stable_window << '\n';
        (*stream_) << "stable_delta=" << config.stable_delta << '\n';
        (*stream_) << "events=" << stats.total_events << '\n';
        (*stream_) << "steps=" << stats.total_steps << '\n';
        (*stream_) << "attempts=" << stats.total_attempts << '\n';
        const std::uint64_t accepted = stats.total_events;
        const std::uint64_t rejected = stats.total_attempts > stats.total_events ? (stats.total_attempts - stats.total_events) : 0;
        (*stream_) << "accepted=" << accepted << '\n';
        (*stream_) << "rejected=" << rejected << '\n';
        (*stream_) << "wall_clock=" << stats.wall_clock_seconds << '\n';
        (*stream_) << "runtime=" << stats.runtime_seconds << '\n';
        (*stream_) << "time=" << stats.simulated_time << '\n';
        (*stream_) << "acceptance=" << stats.acceptance_rate << '\n';
        (*stream_) << "sum_rate_final=" << stats.final_total_rate << '\n';
        (*stream_) << "avg_attempts=" << stats.average_attempts << '\n';
        (*stream_) << "alias_rebuilds=" << stats.alias_rebuilds << '\n';
        (*stream_) << "sum_rate_history_size=" << stats.rate_history.size() << '\n';
        if (!stats.rate_history.empty()) {
            (*stream_) << "sum_rate_history_head";
            const std::size_t head = std::min<std::size_t>(5, stats.rate_history.size());
            for (std::size_t i = 0; i < head; ++i) {
                (*stream_) << (i == 0 ? "=" : ",") << stats.rate_history[i];
            }
            (*stream_) << '\n';
        }
        (*stream_) << "active_count_history_size=" << stats.active_count_history.size() << '\n';
        if (!stats.active_count_history.empty()) {
            (*stream_) << "active_count_history_head";
            const std::size_t head = std::min<std::size_t>(5, stats.active_count_history.size());
            for (std::size_t i = 0; i < head; ++i) {
                (*stream_) << (i == 0 ? "=" : ",") << stats.active_count_history[i];
            }
            (*stream_) << '\n';
        }
        (*stream_) << "strategy_fraction_history_size=" << stats.strategy_fraction_history.size() << '\n';
        if (!stats.strategy_fraction_history.empty()) {
            (*stream_) << "strategy_fraction_history_head";
            const std::size_t head = std::min<std::size_t>(5, stats.strategy_fraction_history.size());
            for (std::size_t i = 0; i < head; ++i) {
                (*stream_) << (i == 0 ? "=" : ",") << stats.strategy_fraction_history[i];
            }
            (*stream_) << '\n';
            (*stream_) << "strategy_fraction_final=" << stats.strategy_fraction_history.back() << '\n';
        }
        (*stream_) << "sampling_time=" << stats.sampling_time_seconds << '\n';
        (*stream_) << "update_time=" << stats.update_time_seconds << '\n';
        (*stream_) << "attempt_ratio_history_size=" << stats.attempt_ratio_history.size() << '\n';
        if (!stats.attempt_ratio_history.empty()) {
            (*stream_) << "attempt_ratio_history_head";
            const std::size_t head = std::min<std::size_t>(5, stats.attempt_ratio_history.size());
            for (std::size_t i = 0; i < head; ++i) {
                (*stream_) << (i == 0 ? "=" : ",") << stats.attempt_ratio_history[i];
            }
            (*stream_) << '\n';
        }
        (*stream_) << "histogram";
        for (std::size_t i = 0; i < stats.strategy_histogram.size(); ++i) {
            (*stream_) << " [" << i << "]=" << stats.strategy_histogram[i];
        }
        (*stream_) << '\n';
        (*stream_) << "stable_detected=" << (stats.stable_detected ? 1 : 0) << '\n';
        stream_->flags(flags);
        stream_->precision(prec);
    }

private:
    std::ostream* stream_{nullptr};
};
