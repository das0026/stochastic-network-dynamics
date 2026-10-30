#include "alg.h"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

#include "commonFunction.hpp"
#include "logging.hpp"
#include "samplers/random.hpp"
#include "samplers/samplingBaseline.hpp"
#include "samplers/samplingDynamicAlias.hpp"

// Entrypoint for all per-run initialization. Validates SimulationState,
// primes caches, and resets statistics before the event loop starts.
void initialize_simulation(const SimulationConfig& config, SimulationState& state, StatsCollector& stats) {
    stats.reset();
    (void)config;

    std::string error;
    if (!state.validate(&error)) {
        throw std::runtime_error("SimulationState validation failed: " + error);
    }

    state.initialize_cache();
    state.print_summary(std::cout);
    stats.set_beta_effective(state.sigma_beta());
}

namespace {

void make_directories(const std::string& dir) {
    if (dir.empty() || dir == "." || dir == "/") {
        return;
    }
    if (::mkdir(dir.c_str(), 0755) == 0) {
        return;
    }
    if (errno == EEXIST) {
        return;
    }
    if (errno == ENOENT) {
        const std::size_t pos = dir.find_last_of("/\\");
        if (pos != std::string::npos) {
            make_directories(dir.substr(0, pos));
            ::mkdir(dir.c_str(), 0755);
        }
    }
}

void ensure_parent_dir(const std::string& path) {
    if (path.empty()) {
        return;
    }
    const std::size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return;
    }
    const std::string dir = path.substr(0, pos);
    if (!dir.empty()) {
        make_directories(dir);
    }
}

struct SampleResult {
    bool valid{false};
    EdgeId edge{0};
    NodeId source{0};
    NodeId target{0};
};

// Draw source nodes uniformly, then pick one of their outgoing edges uniformly.
SampleResult sample_edge_node_uniform(const SimulationState& state) {
    SampleResult result;
    const auto node_count = state.graph().node_count();
    if (node_count == 0) {
        return result;
    }

    for (std::size_t attempt = 0; attempt < node_count; ++attempt) {
        const NodeId node = static_cast<NodeId>(Random::uniform_index(node_count));
        const auto& outgoing = state.graph().outgoing_edges(node);
        if (outgoing.empty()) {
            continue;
        }
        const EdgeId edge = outgoing[Random::uniform_index(outgoing.size())];
        const auto endpoints = state.graph().edge_endpoints(edge);
        result.valid = true;
        result.edge = edge;
        result.source = endpoints.first;
        result.target = endpoints.second;
        return result;
    }

    for (NodeId node = 0; node < node_count; ++node) {
        const auto& outgoing = state.graph().outgoing_edges(node);
        if (outgoing.empty()) {
            continue;
        }
        const EdgeId edge = outgoing[Random::uniform_index(outgoing.size())];
        const auto endpoints = state.graph().edge_endpoints(edge);
        result.valid = true;
        result.edge = edge;
        result.source = endpoints.first;
        result.target = endpoints.second;
        return result;
    }

    return result;
}

// Treat every directed edge equally regardless of its source degree.
SampleResult sample_edge_uniform(const SimulationState& state) {
    SampleResult result;
    const auto edge_count = state.graph().edge_count();
    if (edge_count == 0) {
        return result;
    }
    const EdgeId edge = static_cast<EdgeId>(Random::uniform_index(edge_count));
    const auto endpoints = state.graph().edge_endpoints(edge);
    result.valid = true;
    result.edge = edge;
    result.source = endpoints.first;
    result.target = endpoints.second;
    return result;
}

// Importance sample edges in proportion to externally supplied weights.
SampleResult sample_edge_weighted(const SimulationState& state) {
    SampleResult result;
    const auto& weights = state.graph().edge_weights();
    if (weights.empty()) {
        return result;
    }
    double total_weight = 0.0;
    for (double weight : weights) {
        if (weight > 0.0) {
            total_weight += weight;
        }
    }
    if (total_weight <= 0.0) {
        return sample_edge_uniform(state);
    }

    double draw = Random::uniform_close_open() * total_weight;
    for (EdgeId edge = 0; edge < weights.size(); ++edge) {
        const double weight = weights[edge];
        if (weight <= 0.0) {
            continue;
        }
        if (draw < weight) {
            const auto endpoints = state.graph().edge_endpoints(edge);
            result.valid = true;
            result.edge = edge;
            result.source = endpoints.first;
            result.target = endpoints.second;
            return result;
        }
        draw -= weight;
    }

    for (EdgeId edge = weights.size(); edge > 0; --edge) {
        const double weight = weights[edge - 1];
        if (weight > 0.0) {
            const auto endpoints = state.graph().edge_endpoints(edge - 1);
            result.valid = true;
            result.edge = edge - 1;
            result.source = endpoints.first;
            result.target = endpoints.second;
            return result;
        }
    }
    return result;
}

SampleResult sample_edge(const SimulationConfig& config, const SimulationState& state) {
    switch (config.selection_mode) {
        case EdgeSelectionMode::NodeUniform:
            return sample_edge_node_uniform(state);
        case EdgeSelectionMode::EdgeUniform:
            return sample_edge_uniform(state);
        case EdgeSelectionMode::EdgeWeighted:
            return sample_edge_weighted(state);
    }
    return {};
}

class StabilityTracker {
public:
    StabilityTracker(std::size_t window, double delta, std::size_t strategy_count)
        : window_(window),
          delta_(std::max(delta, 0.0)),
          min_queues_(strategy_count),
          max_queues_(strategy_count) {}

    bool enabled() const {
        return window_ > 0 && !min_queues_.empty();
    }

    bool push(const std::vector<std::size_t>& histogram, std::size_t node_count) {
        if (!enabled() || node_count == 0) {
            return false;
        }
        const std::size_t current_index = cursor_;
        for (std::size_t i = 0; i < min_queues_.size(); ++i) {
            const double share = (i < histogram.size())
                                     ? static_cast<double>(histogram[i]) / static_cast<double>(node_count)
                                     : 0.0;
            auto& minq = min_queues_[i];
            while (!minq.empty() && minq.back().second >= share) {
                minq.pop_back();
            }
            minq.emplace_back(current_index, share);

            auto& maxq = max_queues_[i];
            while (!maxq.empty() && maxq.back().second <= share) {
                maxq.pop_back();
            }
            maxq.emplace_back(current_index, share);
        }

        ++cursor_;
        const std::size_t threshold = (cursor_ > window_) ? cursor_ - window_ : 0;
        for (std::size_t i = 0; i < min_queues_.size(); ++i) {
            auto& minq = min_queues_[i];
            while (!minq.empty() && minq.front().first < threshold) {
                minq.pop_front();
            }
            auto& maxq = max_queues_[i];
            while (!maxq.empty() && maxq.front().first < threshold) {
                maxq.pop_front();
            }
        }

        if (filled_ < window_) {
            ++filled_;
            return false;
        }
        for (std::size_t i = 0; i < min_queues_.size(); ++i) {
            const double min_val = min_queues_[i].empty() ? 0.0 : min_queues_[i].front().second;
            const double max_val = max_queues_[i].empty() ? 0.0 : max_queues_[i].front().second;
            if ((max_val - min_val) > delta_) {
                return false;
            }
        }
        return true;
    }

private:
    std::size_t window_{0};
    double delta_{0.0};
    std::size_t cursor_{0};
    std::size_t filled_{0};
    std::vector<std::deque<std::pair<std::size_t, double>>> min_queues_;
    std::vector<std::deque<std::pair<std::size_t, double>>> max_queues_;
};

class LocalUpdater {
public:
    LocalUpdater(const SimulationConfig& config, SimulationState& state)
        : config_(config), state_(state), dynamics_(egt::dynamics_seed(config.egt_stream_seed)) {}

    bool maybe_mutation(std::vector<EdgeId>& changed_edges) {
        if (config_.mutation_rate <= 0.0 || state_.graph().node_count() == 0) {
            return false;
        }
        if (uniform_close_open() >= config_.mutation_rate) {
            return false;
        }
        if (state_.strategies().strategy_count() <= 1) {
            return false;
        }
        const NodeId node = static_cast<NodeId>(uniform_index(state_.graph().node_count()));
        const StrategyId current = state_.graph().strategy(node);
        const std::size_t strat_count = state_.strategies().strategy_count();
        StrategyId candidate = current;
        std::size_t attempts = 0;
        while (candidate == current && attempts < strat_count) {
            candidate = static_cast<StrategyId>(uniform_index(strat_count));
            ++attempts;
        }
        if (candidate == current) {
            candidate = static_cast<StrategyId>((static_cast<std::size_t>(current) + 1) % strat_count);
        }
        state_.mutate_node(node, candidate, &changed_edges);
        return true;
    }

    bool maybe_weight_adjust(std::vector<EdgeId>& changed_edges) {
        if (config_.weight_perturb_prob <= 0.0 || state_.graph().edge_count() == 0) {
            return false;
        }
        if (uniform_close_open() >= config_.weight_perturb_prob) {
            return false;
        }
        const EdgeId edge = static_cast<EdgeId>(uniform_index(state_.graph().edge_count()));
        const double current = state_.graph().edge_weight(edge);
        const double scale = config_.weight_perturb_scale;
        const double delta = (uniform_close_open() * 2.0 - 1.0) * scale;
        const double new_weight = std::max(0.0, current * (1.0 + delta));
        const bool needs_rebuild = state_.update_edge_weight(edge, new_weight);
        if (!needs_rebuild) {
            changed_edges.push_back(edge);
        }
        return needs_rebuild;
    }

private:
    double uniform_close_open() {
        return config_.egt_rng_mode == "legacy" ? Random::uniform_close_open() : dynamics_.uniform_close_open();
    }

    std::size_t uniform_index(std::size_t bound) {
        return config_.egt_rng_mode == "legacy" ? Random::uniform_index(bound) : dynamics_.uniform_index(bound);
    }

    const SimulationConfig& config_;
    SimulationState& state_;
    egt::RandomStream dynamics_;
};

} // namespace

void run_event_loop_naive(const SimulationConfig& config, SimulationState& state, StatsCollector& stats) {
    stats.set_cpu_timing_enabled(config.cpu_timing);
    stats.set_event_timing_enabled(config.egt_event_timing);
    auto& workload = stats.egt_workload();
    const auto initial_refreshes = state.rate_refreshes();
    const auto initial_changes = state.rate_changes();
    using clock = std::chrono::steady_clock;
    auto to_seconds = [](const clock::time_point& start, const clock::time_point& end) {
        return std::chrono::duration<double>(end - start).count();
    };

    const double cpu_loop_start = worker_cpu::seconds();
    const auto start_time = clock::now();
    const std::uint64_t max_steps = config.max_steps;
    const std::size_t desired_batch = std::max<std::size_t>(1, config.update_mode == UpdateMode::KSync
                                                                 ? config.k_sync_events
                                                                 : 1);
    const std::size_t node_count = state.graph().node_count();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    StabilityTracker stability(config.stable_window, config.stable_delta, state.strategies().strategy_count());

    auto ensure_invariants = [&]() {
        if (config.enable_asserts) {
            state.assert_invariants();
            ++workload.invariant_checks;
        }
    };
    ensure_invariants();

    stats.set_node_count(node_count);
    stats.record_strategy_fraction(state.strategy_fraction(StrategyId{0}));
    stats.record_rate(nan);
    stats.record_active_count(state.active_edge_count());

    std::ofstream event_log;
    bool log_events = !config.event_log_path.empty();
    bool event_header_written = false;
    if (log_events) {
        ensure_parent_dir(config.event_log_path);
        event_log.open(config.event_log_path, std::ios::out | std::ios::trunc);
        if (!event_log) {
            throw std::runtime_error("failed to open event log: " + config.event_log_path);
        }
    }

    std::size_t event_index = 0;
    auto log_event = [&](std::size_t step_id,
                         EdgeId edge,
                         NodeId source,
                         NodeId target,
                         StrategyId old_strategy,
                         StrategyId new_strategy,
                         double adoption_prob,
                         const std::string& strategy_dist) {
        if (!log_events) {
            return;
        }
        if (config.event_log_stride > 1 && (event_index % config.event_log_stride) != 0) {
            return;
        }
        if (!event_header_written) {
            event_log << "event,step,backend,edge,source,target,old_strategy,new_strategy,selection_prob,adoption_prob,";
            event_log << "edge_rate_before,edge_rate_after,sum_rate_before,sum_rate_after,active_before,active_after,";
            event_log << "mutation,weight_adjust,rebuild,strategy_distribution\n";
            event_header_written = true;
        }
        event_log << event_index << ',' << step_id << ",Rejection," << edge << ',' << source << ',' << target << ','
                  << static_cast<int>(old_strategy) << ',' << static_cast<int>(new_strategy) << ','
                  << 0.0 << ',' << adoption_prob << ",nan,nan,nan,nan,0,0,0,0,0," << strategy_dist << '\n';
    };

    std::vector<std::uint8_t> target_used(node_count, 0);
    std::vector<NodeId> touched_targets;
    touched_targets.reserve(desired_batch);
    auto reset_targets = [&]() {
        for (NodeId node : touched_targets) {
            if (node < target_used.size()) {
                target_used[node] = 0;
            }
        }
        touched_targets.clear();
    };

    StopReason stop_reason = StopReason::None;
    std::size_t zero_rate_failures = 0;
    std::size_t step_count = 0;

    while (max_steps == 0 || step_count < max_steps) {
        if (!state.has_active_edges()) {
            stop_reason = StopReason::ZeroRate;
            break;
        }

        ++step_count;
        stats.record_step();
        reset_targets();
        std::size_t successes = 0;
        const std::size_t attempt_limit = std::max<std::size_t>(state.graph().edge_count() * 4, desired_batch * 4);
        std::size_t attempts = 0;

        while (successes < desired_batch && attempts < attempt_limit) {
            const double cpu_sample_start = worker_cpu::read(config.cpu_timing);
            const auto sample_start = config.egt_event_timing ? clock::now() : clock::time_point{};
            ++workload.sample_calls;
            SampleResult sample = sample_edge(config, state);
            const auto sample_end = config.egt_event_timing ? clock::now() : clock::time_point{};
            const double cpu_sample_end = worker_cpu::read(config.cpu_timing);
            const auto update_start = config.egt_event_timing && config.cpu_timing ? clock::now() : sample_end;
            workload.event_clock_reads += config.egt_event_timing ? 2 + static_cast<unsigned>(config.cpu_timing) : 0;
            stats.add_cpu_sampling_time(cpu_sample_end - cpu_sample_start);
            stats.add_sampling_time(to_seconds(sample_start, sample_end));
            if (!sample.valid) {
                stop_reason = StopReason::SamplerDrained;
                break;
            }
            ++attempts;
            stats.record_attempt();

            if (sample.target < node_count && target_used[sample.target]) {
                continue;
            }

            const StrategyId source_strategy = state.graph().strategy(sample.source);
            const StrategyId target_strategy = state.graph().strategy(sample.target);
            if (source_strategy == target_strategy) {
                continue;
            }

            const double ui = state.payoff_cache().utility(sample.source);
            const double uj = state.payoff_cache().utility(sample.target);
            const double adoption_probability = state.sigma().adoption_probability(ui, uj);
            if (Random::uniform_close_open() >= adoption_probability) {
                continue;
            }

            if (sample.target < node_count) {
                target_used[sample.target] = 1;
                touched_targets.push_back(sample.target);
            }

            state.strategies().set(sample.source, target_strategy);
            state.on_strategy_adopted(sample.source, source_strategy, target_strategy, nullptr, false);

            const auto update_end = config.egt_event_timing ? clock::now() : clock::time_point{};
            workload.event_clock_reads += config.egt_event_timing;
            ++workload.strategy_changes;
            const double cpu_update_end = worker_cpu::read(config.cpu_timing);
            stats.add_update_time(to_seconds(update_start, update_end));
            stats.add_cpu_update_time(cpu_update_end - cpu_sample_end);

            ++successes;
            ++event_index;
            const std::string strategy_dist = log_events ? format_strategy_distribution(state.strategy_population(), node_count) : std::string{};
            log_event(step_count,
                      sample.edge,
                      sample.source,
                      sample.target,
                      source_strategy,
                      target_strategy,
                      adoption_probability,
                      strategy_dist);

            stats.record_event();
            stats.record_attempt_ratio();
            stats.record_strategy_fraction(state.strategy_fraction(StrategyId{0}));
            stats.record_rate(nan);
            stats.record_active_count(state.active_edge_count());
        }

        if (successes == 0) {
            if (stop_reason == StopReason::SamplerDrained) {
                break;
            }
            ++zero_rate_failures;
            if (zero_rate_failures < std::max<std::size_t>(1, config.zero_rate_grace)) {
                continue;
            }
            stop_reason = StopReason::ZeroRate;
            break;
        }
        zero_rate_failures = 0;

        bool stable_hit = false;
        if (stability.enabled()) {
            if (stability.push(state.strategy_population(), node_count)) {
                stats.set_stable_detected(true);
                stop_reason = StopReason::Stable;
                stable_hit = true;
            }
        }
        if (stable_hit) {
            break;
        }
    }

    if (stop_reason == StopReason::None && max_steps > 0 && stats.snapshot().total_steps >= max_steps) {
        stop_reason = StopReason::MaxSteps;
    } else if (stop_reason == StopReason::None) {
        stop_reason = StopReason::ZeroRate;
    }

    workload.rate_refreshes = state.rate_refreshes() - initial_refreshes;
    workload.rate_changes = state.rate_changes() - initial_changes;
    stats.set_stop_reason(stop_reason);
    const auto end_time = clock::now();
    stats.set_cpu_loop_time(worker_cpu::seconds() - cpu_loop_start);
    stats.set_wall_clock(to_seconds(start_time, end_time));
    stats.finalize_acceptance();
    stats.finalize_runtime();

    const auto& summary = stats.snapshot();
    double avg_attempts = summary.total_events > 0
                              ? static_cast<double>(summary.total_attempts) / static_cast<double>(summary.total_events)
                              : 0.0;
    stats.set_average_attempts(avg_attempts);
    stats.set_final_total_rate(nan);
    stats.set_strategy_histogram(state.strategy_population());
}


// Core step-based execution loops.
struct StepResult {
    std::size_t successes{0};
    StopReason reason{StopReason::None};
};

static const char* sampler_name(SamplerBackend backend) {
    switch (backend) {
        case SamplerBackend::Fenwick: return "Fenwick";
        case SamplerBackend::DynamicAlias: return "Alias";
        case SamplerBackend::Rejection: return "Rejection";
        case SamplerBackend::ProposalArray: return "PA";
        case SamplerBackend::ProposalArrayStar: return "PA*";
        case SamplerBackend::BUS: return "BUS";
        case SamplerBackend::FT: return "FT";
        case SamplerBackend::FTExact: return "FTExact";
    }
    return "Unknown";
}

void run_fenwick_alias_batches(const SimulationConfig& config,
                               SimulationState& state,
                               ISampler& sampler,
                               StatsCollector& stats,
                               FenwickSampler* fenwick_sampler_ptr,
                               DynamicAliasSampler* alias_sampler_ptr) {
    stats.set_cpu_timing_enabled(config.cpu_timing);
    stats.set_event_timing_enabled(config.egt_event_timing);
    auto& workload = stats.egt_workload();
    const auto initial_refreshes = state.rate_refreshes();
    const auto initial_changes = state.rate_changes();
    using clock = std::chrono::steady_clock;
    auto to_seconds = [](const clock::time_point& start, const clock::time_point& end) {
        return std::chrono::duration<double>(end - start).count();
    };

    const double rate_eps = SimulationState::rate_epsilon();
    const double cpu_loop_start = worker_cpu::seconds();
    const auto start_time = clock::now();
    const std::size_t node_count = state.graph().node_count();
    const std::size_t desired_batch = std::max<std::size_t>(1, config.update_mode == UpdateMode::KSync
                                                                 ? config.k_sync_events
                                                                 : 1);
    const std::uint64_t max_steps = config.max_steps;

    StabilityTracker stability(config.stable_window, config.stable_delta, state.strategies().strategy_count());
    LocalUpdater updater(config, state);

    auto ensure_invariants = [&]() {
        if (config.enable_asserts) {
            state.assert_invariants();
            ++workload.invariant_checks;
        }
    };
    ensure_invariants();

    stats.set_node_count(node_count);
    stats.record_rate(state.total_rate());
    stats.record_strategy_fraction(state.strategy_fraction(StrategyId{0}));
    stats.record_active_count(state.active_edge_count());

    std::ofstream event_log;
    bool log_events = !config.event_log_path.empty();
    bool event_header_written = false;
    if (log_events) {
        ensure_parent_dir(config.event_log_path);
        event_log.open(config.event_log_path, std::ios::out | std::ios::trunc);
        if (!event_log) {
            throw std::runtime_error("failed to open event log: " + config.event_log_path);
        }
    }

    std::size_t event_index = 0;
    const char* backend_name = sampler_name(config.sampler_backend);

    auto log_event = [&](std::size_t step_id,
                         EdgeId edge,
                         NodeId source,
                         NodeId target,
                         StrategyId old_strategy,
                         StrategyId new_strategy,
                         double selection_prob,
                         double adoption_prob,
                         double edge_rate_before,
                         double edge_rate_after,
                         double total_rate_before,
                         double total_rate_after,
                         std::size_t active_before,
                         std::size_t active_after,
                         bool mutated,
                         bool weight_adjusted,
                         bool sampler_rebuild,
                         const std::string& strategy_dist) {
        if (!log_events) {
            return;
        }
        if (config.event_log_stride > 1 && (event_index % config.event_log_stride) != 0) {
            return;
        }
        if (!event_header_written) {
            event_log << "event,step,backend,edge,source,target,old_strategy,new_strategy,selection_prob,adoption_prob,";
            event_log << "edge_rate_before,edge_rate_after,sum_rate_before,sum_rate_after,active_before,active_after,";
            event_log << "mutation,weight_adjust,rebuild,strategy_distribution\n";
            event_header_written = true;
        }
        event_log << event_index << ',' << step_id << ',' << backend_name << ',' << edge << ',' << source << ',' << target << ','
                  << static_cast<int>(old_strategy) << ',' << static_cast<int>(new_strategy) << ','
                  << selection_prob << ',' << adoption_prob << ',' << edge_rate_before << ',' << edge_rate_after << ','
                  << total_rate_before << ',' << total_rate_after << ',' << active_before << ',' << active_after << ','
                  << (mutated ? 1 : 0) << ',' << (weight_adjusted ? 1 : 0) << ',' << (sampler_rebuild ? 1 : 0) << ','
                  << strategy_dist << '\n';
    };

    std::vector<std::uint8_t> target_used(node_count, 0);
    std::vector<NodeId> touched_targets;
    touched_targets.reserve(desired_batch);
    auto reset_targets = [&]() {
        for (NodeId node : touched_targets) {
            if (node < target_used.size()) {
                target_used[node] = 0;
            }
        }
        touched_targets.clear();
    };

    std::vector<EdgeId> changed_edges;
    changed_edges.reserve(desired_batch * 4);

    StopReason stop_reason = StopReason::None;
    std::size_t zero_rate_failures = 0;
    std::size_t step_count = 0;

    while (state.total_rate() > rate_eps && (max_steps == 0 || step_count < max_steps)) {
        if (config.da_diagnostics && alias_sampler_ptr) {
            alias_sampler_ptr->observe_diagnostics();
        }
        ++step_count;
        stats.record_step();
        reset_targets();
        changed_edges.clear();
        bool sampler_rebuild = false;
        std::size_t successes = 0;

        const std::size_t attempt_limit = std::max<std::size_t>(
            std::max<std::size_t>(state.active_edge_count(), desired_batch * 4),
            desired_batch);
        std::size_t attempts = 0;

        while (successes < desired_batch && attempts < attempt_limit) {
            const double total_weight = sampler.total_weight();
            if (total_weight <= rate_eps) {
                stop_reason = StopReason::ZeroRate;
                break;
            }
            const double cpu_sample_start = worker_cpu::read(config.cpu_timing);
            const auto sample_start = config.egt_event_timing ? clock::now() : clock::time_point{};
            ++workload.sample_calls;
            const EdgeId edge = sampler.sample();
            const auto sample_end = config.egt_event_timing ? clock::now() : clock::time_point{};
            const double cpu_sample_end = worker_cpu::read(config.cpu_timing);
            const auto update_start = config.egt_event_timing && config.cpu_timing ? clock::now() : sample_end;
            workload.event_clock_reads += config.egt_event_timing ? 2 + static_cast<unsigned>(config.cpu_timing) : 0;
            stats.add_cpu_sampling_time(cpu_sample_end - cpu_sample_start);
            stats.add_sampling_time(to_seconds(sample_start, sample_end));
            if (edge == kInvalidEdge) {
                stop_reason = StopReason::SamplerDrained;
                break;
            }
            if (edge >= state.graph().edge_count()) {
                stop_reason = StopReason::Error;
                break;
            }
            ++attempts;

            const auto endpoints = state.graph().edge_endpoints(edge);
            const NodeId source = endpoints.first;
            const NodeId target = endpoints.second;
            if (target < node_count && target_used[target]) {
                continue;
            }

            const StrategyId source_strategy = state.graph().strategy(source);
            const StrategyId target_strategy = state.graph().strategy(target);
            stats.record_attempt();

            if (source_strategy == target_strategy) {
                state.refresh_edge_activity(edge);
                sampler.update_weight(edge, state.edge_rate(edge));
                ++workload.sampler_update_calls;
                continue;
            }

            const double selection_prob = state.selection_probability(edge);
            const double edge_rate_before = state.edge_rate(edge);
            const double total_rate_before = state.total_rate();
            const std::size_t active_before = state.active_edge_count();

            state.strategies().set(source, target_strategy);
            state.on_strategy_adopted(source, source_strategy, target_strategy, &changed_edges);
            bool mutated = updater.maybe_mutation(changed_edges);
            bool weight_adjusted = updater.maybe_weight_adjust(changed_edges);
            if (weight_adjusted) {
                sampler_rebuild = true;
            }
            workload.strategy_changes += mutated;

            ensure_invariants();

            const double total_rate_after = state.total_rate();
            const std::size_t active_after = state.active_edge_count();
            const double edge_rate_after = state.edge_rate(edge);
            const auto update_end = config.egt_event_timing ? clock::now() : clock::time_point{};
            workload.event_clock_reads += config.egt_event_timing;
            ++workload.strategy_changes;
            const double cpu_update_end = worker_cpu::read(config.cpu_timing);
            stats.add_update_time(to_seconds(update_start, update_end));
            stats.add_cpu_update_time(cpu_update_end - cpu_sample_end);

            ++successes;
            target_used[target] = 1;
            touched_targets.push_back(target);

            const double adoption_prob = selection_prob > 0.0 ? (edge_rate_before / selection_prob) : 1.0;
            ++event_index;
            const std::string strategy_dist = log_events ? format_strategy_distribution(state.strategy_population(), node_count) : std::string{};
            log_event(step_count,
                      edge,
                      source,
                      target,
                      source_strategy,
                      target_strategy,
                      selection_prob,
                      adoption_prob,
                      edge_rate_before,
                      edge_rate_after,
                      total_rate_before,
                      total_rate_after,
                      active_before,
                      active_after,
                      mutated,
                      weight_adjusted,
                      sampler_rebuild,
                      strategy_dist);

            stats.record_event();
            stats.record_attempt_ratio();
            stats.record_rate(total_rate_after);
            stats.record_strategy_fraction(state.strategy_fraction(StrategyId{0}));
            stats.record_active_count(active_after);

            // Stability/weak-stop checks now run once per batch after the loop.
        }

        reset_targets();
        if (successes == 0) {
            if (stop_reason == StopReason::SamplerDrained) {
                break;
            }
            ++zero_rate_failures;
            if (zero_rate_failures < std::max<std::size_t>(1, config.zero_rate_grace)) {
                continue;
            }
            stop_reason = StopReason::ZeroRate;
            break;
        }
        zero_rate_failures = 0;

        if (sampler_rebuild) {
            if (fenwick_sampler_ptr) {
                fenwick_sampler_ptr->build(state.edge_rates());
                ++workload.sampler_build_calls;
            } else if (alias_sampler_ptr) {
                const auto& rates = state.edge_rates();
                for (std::size_t edge = 0; edge < rates.size(); ++edge) {
                    alias_sampler_ptr->update_weight(static_cast<EdgeId>(edge), rates[edge]);
                    ++workload.sampler_update_calls;
                }
            } else {
                sampler.build(state.edge_rates());
                ++workload.sampler_build_calls;
            }
        } else if (!changed_edges.empty()) {
            std::sort(changed_edges.begin(), changed_edges.end());
            changed_edges.erase(std::unique(changed_edges.begin(), changed_edges.end()), changed_edges.end());
            for (EdgeId changed_edge : changed_edges) {
                sampler.update_weight(changed_edge, state.edge_rate(changed_edge));
                ++workload.sampler_update_calls;
            }
        }

        bool stable_hit = false;
        if (stability.enabled()) {
            if (stability.push(state.strategy_population(), node_count)) {
                stats.set_stable_detected(true);
                stop_reason = StopReason::Stable;
                stable_hit = true;
            }
        }
        bool weak_hit = false;
        if (!stable_hit && config.enable_weak_stop && config.weak_rate_threshold > 0.0 &&
            state.total_rate() < config.weak_rate_threshold) {
            stop_reason = StopReason::WeakRate;
            weak_hit = true;
        }

        if (stable_hit || weak_hit) {
            break;
        }
    }

    if (stop_reason == StopReason::ZeroRate && state.total_rate() > rate_eps) {
        stop_reason = StopReason::SamplerDrained;
    }
    if (stop_reason == StopReason::None && max_steps > 0 && stats.snapshot().total_steps >= max_steps) {
        stop_reason = StopReason::MaxSteps;
    } else if (stop_reason == StopReason::None) {
        stop_reason = StopReason::ZeroRate;
    }

    workload.rate_refreshes = state.rate_refreshes() - initial_refreshes;
    workload.rate_changes = state.rate_changes() - initial_changes;
    stats.set_stop_reason(stop_reason);
    const auto end_time = clock::now();
    stats.set_cpu_loop_time(worker_cpu::seconds() - cpu_loop_start);
    stats.set_wall_clock(to_seconds(start_time, end_time));
    stats.finalize_acceptance();
    stats.finalize_runtime();
    const auto& summary = stats.snapshot();
    double avg_attempts = summary.total_events > 0
                              ? static_cast<double>(summary.total_attempts) / static_cast<double>(summary.total_events)
                              : 0.0;
    stats.set_average_attempts(avg_attempts);
    stats.set_final_total_rate(state.total_rate());
    stats.set_strategy_histogram(state.strategy_population());
}

void run_event_loop(const SimulationConfig& config, SimulationState& state, ISampler& sampler, StatsCollector& stats) {
    if (config.sampler_backend == SamplerBackend::Rejection) {
        run_event_loop_naive(config, state, stats);
        return;
    }
    run_fenwick_alias_batches(config,
                              state,
                              sampler,
                              stats,
                              dynamic_cast<FenwickSampler*>(&sampler),
                              dynamic_cast<DynamicAliasSampler*>(&sampler));
}
