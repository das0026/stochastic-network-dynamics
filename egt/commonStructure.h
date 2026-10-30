#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "samplers/baseTypes.hpp"

enum class SamplerBackend {
    Rejection,
    Fenwick,
    DynamicAlias,
    RejectionNaive,
    ProposalArray,
    ProposalArrayStar,
    BUS,
    FT,
    FTExact
};

enum class EdgeProbMode {
    Uniform,
    SourceInDegreeInverse,
    PowerLaw
};

enum class GraphGenerator {
    Custom,
    Grid,
    ErdosRenyi,
    BarabasiAlbert
};

enum class InitialStrategyMode {
    Random,
    Cluster,
    Ratio
};

// Dense payoff table supporting any strategy count (defaults to 2x2 / 3x3 helpers).
struct PayoffMatrix {
    std::size_t strategy_count{0};
    std::vector<double> values;

    double at(StrategyId row, StrategyId column) const {
        const std::size_t r = static_cast<std::size_t>(row);
        const std::size_t c = static_cast<std::size_t>(column);
        if (strategy_count == 0) {
            return 0.0;
        }
        const std::size_t index = r * strategy_count + c;
        if (index >= values.size()) {
            return 0.0;
        }
        return values[index];
    }

    static PayoffMatrix make_two_strategy(double aa, double ab, double ba, double bb) {
        PayoffMatrix matrix;
        matrix.strategy_count = 2;
        matrix.values = {aa, ab, ba, bb};
        return matrix;
    }

    static PayoffMatrix make_three_strategy(const std::array<double, 9>& entries) {
        PayoffMatrix matrix;
        matrix.strategy_count = 3;
        matrix.values.assign(entries.begin(), entries.end());
        return matrix;
    }
};

enum class EdgeSelectionMode {
    NodeUniform,
    EdgeUniform,
    EdgeWeighted
};

enum class UpdateMode {
    AsyncSingle,
    KSync
};

enum class UtilityAggregation {
    Average,
    Sum
};

enum class UtilityTransform {
    None,
    Log1p
};

enum class SigmaRuleType {
    Fermi,
    Linear,
    Exp,
    Rectifier
};

enum class BetaMode {
    Fixed,
    Auto
};

enum class StopReason {
    None,
    ZeroRate,
    MaxSteps,
    WeakRate,
    SamplerDrained,
    Absorbed,
    Stable,
    Error
};
struct SimulationStats {
    std::uint64_t total_events{0};
    std::uint64_t total_attempts{0};
    std::uint64_t total_steps{0};
    double simulated_time{0.0};
    double wall_clock_seconds{0.0};
    double runtime_seconds{0.0};
    double acceptance_rate{0.0};
    double final_total_rate{0.0};
    double average_attempts{0.0};
    std::size_t alias_rebuilds{0};
    std::vector<double> rate_history;
    std::vector<double> strategy_fraction_history;
    std::vector<std::size_t> active_count_history;
    double sampling_time_seconds{0.0};
    double update_time_seconds{0.0};
    double cpu_sample_time_seconds{0.0};
    double cpu_update_time_seconds{0.0};
    double cpu_total_time_seconds{0.0};
    double cpu_loop_time_seconds{0.0};
    bool cpu_timing_enabled{true};
    std::vector<double> attempt_ratio_history;
    std::vector<std::size_t> strategy_histogram;
    StopReason stop_reason{StopReason::None};
    std::size_t node_count{0};
    double beta_effective{0.0};
    bool stable_detected{false};
};

inline const char* stop_reason_name(StopReason reason) {
    switch (reason) {
        case StopReason::ZeroRate:
            return "zero_rate";
        case StopReason::MaxSteps:
            return "max_steps";
        case StopReason::WeakRate:
            return "weak_rate";
        case StopReason::SamplerDrained:
            return "sampler_drained";
        case StopReason::Absorbed:
            return "absorbed";
        case StopReason::Stable:
            return "stable";
        case StopReason::Error:
            return "error";
        case StopReason::None:
        default:
            return "none";
    }
}

struct InitialState {
    std::size_t strategy_count{0};
    std::vector<StrategyId> strategies;
    PayoffMatrix payoff;
};
