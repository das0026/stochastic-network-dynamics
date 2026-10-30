#pragma once

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "commonStructure.h"
#include "argument.hpp"

inline std::string join_arguments(const std::vector<std::string>& args) {
    std::ostringstream out;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i > 0) {
            out << ' ';
        }
        if (args[i].find(' ') != std::string::npos) {
            out << '"' << args[i] << '"';
        } else {
            out << args[i];
        }
    }
    return out.str();
}

inline void emit_config_snapshot(std::ostream& out, const SimulationConfig& config) {
    out << "graph_type=" << static_cast<int>(config.graph_type) << '\n';
    out << "graph_path=" << config.graph_path << '\n';
    out << "graph_seed=" << config.graph_seed << '\n';
    out << "grid_width=" << config.grid_width << '\n';
    out << "grid_height=" << config.grid_height << '\n';
    out << "er_nodes=" << config.er_nodes << '\n';
    out << "er_probability=" << config.er_probability << '\n';
    out << "ba_nodes=" << config.ba_nodes << '\n';
    out << "ba_m=" << config.ba_m << '\n';
    out << "beta=" << config.beta << '\n';
    out << "beta_mode=" << (config.beta_mode == BetaMode::Auto ? "auto" : "fixed") << '\n';
    out << "sampler_backend=" << static_cast<int>(config.sampler_backend) << '\n';
    out << "selection_mode=" << static_cast<int>(config.selection_mode) << '\n';
    out << "update_mode=" << (config.update_mode == UpdateMode::KSync ? "ksync" : "async") << '\n';
    out << "k_sync_events=" << config.k_sync_events << '\n';
    out << "max_steps=" << config.max_steps << '\n';
    out << "weak_stop=" << (config.enable_weak_stop ? 1 : 0) << '\n';
    out << "weak_rate_threshold=" << config.weak_rate_threshold << '\n';
    out << "mutation_rate=" << config.mutation_rate << '\n';
    out << "weight_perturb_prob=" << config.weight_perturb_prob << '\n';
    out << "weight_perturb_scale=" << config.weight_perturb_scale << '\n';
    out << "strategy_count=" << config.strategy_count << '\n';
    out << "rng_seed=" << config.rng_seed << '\n';
    out << "egt_rng_mode=" << config.egt_rng_mode << '\n';
    out << "egt_event_timing=" << config.egt_event_timing << '\n';
    out << "egt_sampler_counters=" << config.egt_sampler_counters << '\n';
    out << "egt_invariants=" << config.enable_asserts << '\n';
    out << "rejection_max_attempts=" << config.rejection_max_attempts << '\n';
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
    out << "utility_aggregation=" << agg_name(config.utility_aggregation) << '\n';
    out << "utility_transform=" << transform_name(config.utility_transform) << '\n';
    out << "sigma_rule=" << sigma_name(config.sigma_rule) << '\n';
    out << "stable_window=" << config.stable_window << '\n';
    out << "stable_delta=" << config.stable_delta << '\n';
}

inline void emit_command_log_block(std::ostream& out,
                                   const std::string& binary,
                                   const std::vector<std::string>& argv,
                                   const SimulationConfig& config,
                                   const std::string& extra_section = {}) {
    out << "binary=" << binary << '\n';
    out << "argv=" << join_arguments(argv) << '\n';
    out << "--- effective_config ---\n";
    emit_config_snapshot(out, config);
    if (!extra_section.empty()) {
        out << extra_section;
        if (extra_section.back() != '\n') {
            out << '\n';
        }
    }
}

inline void write_command_log(const std::string& path,
                              const std::string& binary,
                              const std::vector<std::string>& argv,
                              const SimulationConfig& config,
                              const std::string& extra_section = {}) {
    if (path.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("failed to open command log: " + path);
    }
    emit_command_log_block(out, binary, argv, config, extra_section);
}

inline std::string format_strategy_distribution(const std::vector<std::size_t>& histogram,
                                                 std::size_t node_count) {
    if (histogram.empty() || node_count == 0) {
        return "";
    }
    std::ostringstream out;
    for (std::size_t i = 0; i < histogram.size(); ++i) {
        if (i > 0) {
            out << '|';
        }
        const double share = static_cast<double>(histogram[i]) /
                              static_cast<double>(node_count);
        out << 's' << i << ':' << share;
    }
    return out.str();
}

inline void emit_stop_report_block(std::ostream& out, const SimulationStats& stats) {
    out << "stop_reason=" << stop_reason_name(stats.stop_reason) << '\n';
    out << "total_events=" << stats.total_events << '\n';
    out << "total_attempts=" << stats.total_attempts << '\n';
    out << "final_total_rate=" << stats.final_total_rate << '\n';
    out << "node_count=" << stats.node_count << '\n';
    out << "strategy_distribution="
        << format_strategy_distribution(stats.strategy_histogram, stats.node_count) << '\n';
}

inline void write_stop_report(const std::string& path, const SimulationStats& stats) {
    if (path.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("failed to open stop log: " + path);
    }
    emit_stop_report_block(out, stats);
}
