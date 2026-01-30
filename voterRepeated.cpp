#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <random>
#include <thread>
#include <vector>

#include "egt/IOcontroller.hpp"
#include "egt/argument.hpp"
#include "egt/logging.hpp"
#include "samplers/random.hpp"
#include "samplers/samplingBaseline.hpp"
#include "samplers/samplingDynamicAlias.hpp"
#include "samplers/samplingExistingMethods.hpp"
#include "voter/stability.hpp"
#include "voter/samplingUtils.hpp"

namespace {

struct DynamicCounters {
    std::size_t weight_inc{0};
    std::size_t weight_dec{0};
    std::size_t edge_add{0};
    std::size_t edge_del{0};
};

// Note: repeated-mode ignores dynamic graph/weight events; only sampling/update
// loops are benchmarked for the chosen sampler backends.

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
    const std::size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return;
    }
    const std::string dir = path.substr(0, pos);
    if (!dir.empty()) {
        make_directories(dir);
    }
}

std::string to_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

SamplerBackend parse_sampler_backend(const std::string& token) {
    const std::string lower = to_lower(token);
    if (lower == "rejection") return SamplerBackend::Rejection;
    if (lower == "rejection-naive" || lower == "rejectionnaive" || lower == "rej-naive") return SamplerBackend::RejectionNaive;
    if (lower == "fenwick") return SamplerBackend::Fenwick;
    if (lower == "alias") return SamplerBackend::DynamicAlias;
    if (lower == "pa") return SamplerBackend::ProposalArray;
    if (lower == "pa*" || lower == "pa_star" || lower == "pa-star") return SamplerBackend::ProposalArrayStar;
    if (lower == "bus") return SamplerBackend::BUS;
    if (lower == "ft") return SamplerBackend::FT;
    if (lower == "ft_exact" || lower == "ft-exact") return SamplerBackend::FTExact;
    throw std::runtime_error("unknown sampler backend: " + token +
                             " (supported: rejection,rejection-naive,fenwick,alias,pa,pa*,bus,ft,ft_exact)");
}

std::vector<SamplerBackend> parse_sampler_list(const std::string& value) {
    std::vector<SamplerBackend> out;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::size_t end = (comma == std::string::npos) ? value.size() : comma;
        if (end > start) {
            out.push_back(parse_sampler_backend(value.substr(start, end - start)));
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

std::string sampler_tag(SamplerBackend backend) {
    switch (backend) {
        case SamplerBackend::Rejection: return "rejection";
        case SamplerBackend::RejectionNaive: return "rejection-naive";
        case SamplerBackend::Fenwick: return "fenwick";
        case SamplerBackend::DynamicAlias: return "alias";
        case SamplerBackend::ProposalArray: return "pa";
        case SamplerBackend::ProposalArrayStar: return "pa_star";
        case SamplerBackend::BUS: return "bus";
        case SamplerBackend::FT: return "ft";
        case SamplerBackend::FTExact: return "ft_exact";
    }
    return "unknown";
}

std::string add_suffix_to_path(const std::string& path, const std::string& suffix, bool force) {
    if (path.empty()) return path;
    if (!force) return path;
    const std::size_t dot = path.find_last_of('.');
    if (dot == std::string::npos) {
        return path + "_" + suffix;
    }
    return path.substr(0, dot) + "_" + suffix + path.substr(dot);
}

bool is_absorbed_histogram(const std::vector<std::size_t>& histogram, std::size_t node_count) {
    if (node_count == 0) {
        return true;
    }
    std::size_t max_count = 0;
    for (std::size_t count : histogram) {
        if (count > max_count) {
            max_count = count;
        }
    }
    return max_count == node_count;
}

} // namespace

struct RunStats {
    std::size_t run_index{0};
    std::uint64_t run_seed{0};
    std::size_t events{0};
    std::size_t attempts{0};
    std::size_t updates{0};
    double sampling_time{0.0};
    double update_time{0.0};
    double runtime{0.0};
    double wall{0.0};
    std::vector<std::size_t> histogram;
    bool stable_hit{false};
    StopReason stop_reason{StopReason::None};
};

static std::string sampler_name(SamplerBackend backend) {
    switch (backend) {
        case SamplerBackend::Rejection: return "Rejection";
        case SamplerBackend::Fenwick: return "Fenwick";
        case SamplerBackend::DynamicAlias: return "Alias";
        case SamplerBackend::RejectionNaive: return "RejectionNaive";
        case SamplerBackend::ProposalArray: return "PA";
        case SamplerBackend::ProposalArrayStar: return "PA*";
        case SamplerBackend::BUS: return "BUS";
        case SamplerBackend::FT: return "FT";
        case SamplerBackend::FTExact: return "FTExact";
    }
    return "Unknown";
}

// Randomly perturb edge weights in-place; factor = U[1-r, 1+r].
static void apply_weight_dynamics(const SimulationConfig& config,
                                  std::vector<double>& proposal_weights,
                                  std::vector<double>& adopt_probs,
                                  std::vector<double>& sampler_weights,
                                  ISampler* sampler,
                                  DynamicCounters& dyn) {
    if (proposal_weights.empty()) {
        return;
    }
    const double r = std::max(0.0, config.dynamic_weight_range);
    const std::size_t batch = std::max<std::size_t>(1, config.dynamic_batch_size);
    for (std::size_t k = 0; k < batch; ++k) {
        const std::size_t edge = Random::uniform_index(proposal_weights.size());
        const double jitter = (Random::uniform_close_open() * 2.0 * r) - r; // in [-r, r]
        const double factor = 1.0 + jitter;
        proposal_weights[edge] = std::max(1e-12, proposal_weights[edge] * factor);
        double adopt = std::clamp(proposal_weights[edge] * config.voter_update_prob, 0.0, 1.0);
        if (adopt <= 0.0) {
            adopt = 1e-12;
        }
        adopt_probs[edge] = adopt;
        sampler_weights[edge] = adopt;
        if (sampler) {
            sampler->update_weight(static_cast<EdgeId>(edge), sampler_weights[edge]);
        }
        if (factor >= 1.0) {
            ++dyn.weight_inc;
        } else {
            ++dyn.weight_dec;
        }
    }
}

// Delete a few edges and rebuild sampler state.
static void apply_edge_dynamics(const SimulationConfig& config,
                                GraphInput& graph,
                                std::vector<double>& proposal_weights,
                                std::vector<double>& adopt_probs,
                                std::vector<double>& sampler_weights,
                                std::vector<std::vector<EdgeId>>& incoming,
                                ISampler* sampler) {
    const std::size_t batch = std::max<std::size_t>(1, config.dynamic_batch_size);
    for (std::size_t k = 0; k < batch; ++k) {
        if (graph.edges.empty()) {
            break;
        }
        const std::size_t idx = Random::uniform_index(graph.edges.size());
        graph.edges.erase(graph.edges.begin() + idx);
        proposal_weights.erase(proposal_weights.begin() + idx);
        adopt_probs.erase(adopt_probs.begin() + idx);
        sampler_weights.erase(sampler_weights.begin() + idx);
    }
    rebuild_sampling_state(config, graph, proposal_weights, adopt_probs, sampler_weights, incoming, sampler);
}

// Add a few random edges and rebuild sampler state.
static void append_edges(GraphInput& graph,
                         std::vector<double>& proposal_weights,
                         std::vector<double>& adopt_probs,
                         std::vector<double>& sampler_weights,
                         std::vector<std::vector<EdgeId>>& incoming,
                         const SimulationConfig& config,
                         ISampler* sampler) {
    const std::size_t batch = std::max<std::size_t>(1, config.dynamic_batch_size);
    if (graph.node_count == 0) {
        return;
    }
    for (std::size_t k = 0; k < batch; ++k) {
        const NodeId u = static_cast<NodeId>(Random::uniform_index(graph.node_count));
        const NodeId v = static_cast<NodeId>(Random::uniform_index(graph.node_count));
        graph.edges.emplace_back(u, v);
    }
    rebuild_sampling_state(config, graph, proposal_weights, adopt_probs, sampler_weights, incoming, sampler);
}

static std::uint64_t derive_seed(std::uint64_t base, std::size_t run_index) {
    std::uint64_t x = base + 0x9e3779b97f4a7c15ull + static_cast<std::uint64_t>(run_index);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x = x ^ (x >> 31);
    return x;
}

RunStats run_once(const SimulationConfig& base_config,
                  const GraphInput& graph_base,
                  const InitialState& init_base,
                  std::size_t run_index,
                  std::uint64_t run_seed) {
    SimulationConfig config = base_config;
    GraphInput graph = graph_base;
    InitialState init = init_base;
    const std::size_t node_count = graph.node_count;
    const std::size_t strategy_types = init.strategy_count > 0 ? init.strategy_count : std::max<std::size_t>(1, config.strategy_count);

    std::vector<StrategyId> strategies = init.strategies;
    if (strategies.size() != node_count) {
        strategies.assign(node_count, StrategyId{0});
    }
    const bool has_custom_strategy = !config.strategy_path.empty();
    // Re-randomize initial strategies per run when using the built-in random initializer.
    if (!has_custom_strategy && config.initial_strategy_mode == InitialStrategyMode::Random && strategy_types > 0) {
        std::mt19937_64 init_rng(run_seed);
        std::uniform_int_distribution<std::size_t> dist(0, strategy_types - 1);
        for (std::size_t node = 0; node < strategies.size(); ++node) {
            strategies[node] = static_cast<StrategyId>(dist(init_rng));
        }
    }

    std::vector<std::size_t> histogram(strategy_types, 0);
    for (StrategyId s : strategies) {
        const std::size_t idx = static_cast<std::size_t>(s);
        if (idx >= histogram.size()) {
            histogram.resize(idx + 1, 0);
        }
        ++histogram[idx];
    }

    std::vector<double> proposal_weights;
    std::vector<double> adopt_probs;
    std::vector<double> sampler_weights;
    rebuild_sampling_arrays(config, graph, proposal_weights, adopt_probs, sampler_weights);
    std::vector<std::vector<EdgeId>> incoming;
    rebuild_incoming(graph, incoming);

    RunStats rs;
    rs.run_index = run_index + 1;
    rs.run_seed = run_seed;
    rs.histogram = histogram;
    DynamicCounters dyn_counts;

    Random::seed(static_cast<std::uint32_t>(run_seed & 0xffffffffu));

    const bool use_naive_sampler = (config.sampler_backend == SamplerBackend::RejectionNaive);
    RejectionSampler rejection;
    FenwickSampler fenwick;
    DynamicAliasSampler alias;
    proposal_array::ProposalArraySampler pa_sampler;
    proposal_array::ProposalArrayStarSampler pa_star_sampler;
    bus_zhang::BucketSampler bus_sampler;
    ft_matias::FTSampler ft_sampler;
    ft_matias::FTExactSampler ft_exact;
    ISampler* sampler = nullptr;
    switch (config.sampler_backend) {
        case SamplerBackend::Rejection:
            rejection.set_max_attempts(config.rejection_max_attempts);
            rejection.build(sampler_weights);
            sampler = &rejection;
            break;
        case SamplerBackend::Fenwick:
            fenwick.build(sampler_weights);
            sampler = &fenwick;
            break;
        case SamplerBackend::DynamicAlias:
            alias.set_rng(RngAdapter{&Random::uniform_index, &Random::uniform_close_open});
            alias.set_max_retries(config.alias_max_retries);
            alias.build(sampler_weights);
            sampler = &alias;
            break;
        case SamplerBackend::ProposalArray:
            pa_sampler.build(sampler_weights);
            sampler = &pa_sampler;
            break;
        case SamplerBackend::ProposalArrayStar:
            pa_star_sampler.build(sampler_weights);
            sampler = &pa_star_sampler;
            break;
        case SamplerBackend::BUS:
            bus_sampler.build(sampler_weights);
            sampler = &bus_sampler;
            break;
        case SamplerBackend::FT:
            ft_sampler.build(sampler_weights);
            sampler = &ft_sampler;
            break;
        case SamplerBackend::FTExact:
            ft_exact.build(sampler_weights);
            sampler = &ft_exact;
            break;
        case SamplerBackend::RejectionNaive:
            break;
    }
    if (!use_naive_sampler && !sampler) {
        throw std::runtime_error("no sampler");
    }

    const std::size_t steps = config.voter_steps > 0 ? config.voter_steps : 1000;
    const std::size_t desired_batch = config.update_mode == UpdateMode::KSync
                                          ? std::max<std::size_t>(1, config.k_sync_events)
                                          : 1;
    StrategyStabilityTracker stability(config.stable_window, config.stable_delta, histogram.size(), graph.node_count);
    bool absorbed = is_absorbed_histogram(histogram, graph.node_count);
    if (absorbed) {
        rs.stop_reason = StopReason::Absorbed;
    }
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    std::vector<std::uint8_t> target_used(graph.node_count, 0);
    std::vector<NodeId> touched_targets;
    touched_targets.reserve(desired_batch);

    for (std::size_t step = 0; step < steps; ++step) {
        if (absorbed) {
            break;
        }
        touched_targets.clear();
        std::size_t successes = 0;
        std::size_t attempts = 0;
        while (successes < desired_batch) {
            const auto sample_start = clock::now();
            const EdgeId edge = use_naive_sampler ? sample_naive_edge(graph, incoming, config.edge_prob_mode)
                                                  : sampler->sample();
            const auto sample_end = clock::now();
            rs.sampling_time += std::chrono::duration<double>(sample_end - sample_start).count();
            if (edge == kInvalidEdge || edge >= graph.edges.size()) {
                break;
            }
            const auto endpoints = graph.edges[edge];
            const NodeId src = endpoints.first;
            const NodeId dst = endpoints.second;
            if (dst < target_used.size() && target_used[dst]) {
                ++attempts;
                continue;
            }
            ++attempts;
            ++rs.attempts;
            const double adopt_p = edge < adopt_probs.size() ? adopt_probs[edge] : 0.0;
            if (use_naive_sampler) {
                if (adopt_p <= 0.0 || Random::uniform_close_open() >= adopt_p) {
                    continue;
                }
            } else if (adopt_p <= 0.0) {
                continue;
            }
            const StrategyId new_strategy = strategies[src];
            const StrategyId old_strategy = strategies[dst];
            if (old_strategy != new_strategy) {
                const std::size_t old_idx = static_cast<std::size_t>(old_strategy);
                if (old_idx < histogram.size() && histogram[old_idx] > 0) {
                    --histogram[old_idx];
                }
                const std::size_t new_idx = static_cast<std::size_t>(new_strategy);
                if (new_idx >= histogram.size()) {
                    histogram.resize(new_idx + 1, 0);
                }
                ++histogram[new_idx];
            }
            strategies[dst] = new_strategy;
            ++rs.events;
            ++rs.updates;
            if (is_absorbed_histogram(histogram, graph.node_count)) {
                absorbed = true;
                rs.stop_reason = StopReason::Absorbed;
                break;
            }
            if (dst < target_used.size()) {
                target_used[dst] = 1;
                touched_targets.push_back(dst);
            }
            ++successes;
        }
        for (NodeId t : touched_targets) {
            if (t < target_used.size()) {
                target_used[t] = 0;
            }
        }
        if (config.dynamic_prob > 0.0 && Random::uniform_close_open() < config.dynamic_prob) {
            const auto dyn_start = clock::now();
            if (config.dynamic_mode == "weights" || config.dynamic_mode == "all") {
                apply_weight_dynamics(config,
                                      proposal_weights,
                                      adopt_probs,
                                      sampler_weights,
                                      use_naive_sampler ? nullptr : sampler,
                                      dyn_counts);
            } else if (config.dynamic_mode == "edges" || config.dynamic_mode == "all") {
                apply_edge_dynamics(config,
                                    graph,
                                    proposal_weights,
                                    adopt_probs,
                                    sampler_weights,
                                    incoming,
                                    use_naive_sampler ? nullptr : sampler);
            }
            const auto dyn_end = clock::now();
            rs.update_time += std::chrono::duration<double>(dyn_end - dyn_start).count();
        }
        if (absorbed) {
            break;
        }
        if (!rs.stable_hit && stability.enabled() && stability.push(histogram)) {
            rs.stable_hit = true;
            rs.stop_reason = StopReason::Stable;
            break;
        }
    }
    auto end = clock::now();
    rs.wall = std::chrono::duration<double>(end - start).count();
    rs.runtime = rs.sampling_time + rs.update_time;
    rs.histogram = histogram;
    if (rs.stop_reason == StopReason::None) {
        rs.stop_reason = StopReason::MaxSteps;
    }
    return rs;
}

int main(int argc, char** argv) {
    SimulationConfig config = parse_arguments(argc, argv);
    if (config.voter_steps == 0) {
        config.voter_steps = 1000;
    }
    std::size_t runs = 10;
    std::size_t workers = 1;
    std::vector<SamplerBackend> samplers;
    std::string summary_csv_path;
    std::string per_run_csv_path;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--runs" && i + 1 < argc) {
            runs = static_cast<std::size_t>(std::stoull(argv[++i]));
        } else if (arg == "--workers" && i + 1 < argc) {
            workers = static_cast<std::size_t>(std::max<long>(1, std::stol(argv[++i])));
        } else if (arg == "--samplers" && i + 1 < argc) {
            samplers = parse_sampler_list(argv[++i]);
        } else if (arg == "--summary-csv" && i + 1 < argc) {
            summary_csv_path = argv[++i];
        } else if (arg == "--per-run-csv" && i + 1 < argc) {
            per_run_csv_path = argv[++i];
        }
    }

    if (samplers.empty()) {
        samplers = {
            SamplerBackend::Rejection,
            SamplerBackend::RejectionNaive,
            SamplerBackend::Fenwick,
            SamplerBackend::DynamicAlias,
            SamplerBackend::ProposalArray,
            SamplerBackend::ProposalArrayStar,
            SamplerBackend::BUS,
            SamplerBackend::FT,
            SamplerBackend::FTExact
        };
    }

    IOController io;
    GraphInput graph = io.load_graph(config);
    InitialState init = io.load_initial_state(config, graph.node_count);

    const std::string base_event_log = config.event_log_path;
    const std::string base_output = config.output_path;
    std::ofstream summary_csv;
    std::ofstream per_run_csv;
    if (!summary_csv_path.empty()) {
        ensure_parent_dir(summary_csv_path);
        summary_csv.open(summary_csv_path, std::ios::out | std::ios::trunc);
        if (!summary_csv) {
            throw std::runtime_error("failed to open summary csv: " + summary_csv_path);
        }
        summary_csv << "sampler,runs,"
                    << "runtime_mean,runtime_std,sampling_time_mean,sampling_time_std,update_time_mean,update_time_std,wall_time_mean,wall_time_std,stable_runs,strategy_mean,"
                    << "events_mean,events_std,attempts_mean,attempts_std,updates_mean,updates_std,rejects_mean,rejects_std\n";
    }
    if (!per_run_csv_path.empty()) {
        ensure_parent_dir(per_run_csv_path);
        per_run_csv.open(per_run_csv_path, std::ios::out | std::ios::trunc);
        if (!per_run_csv) {
            throw std::runtime_error("failed to open per-run csv: " + per_run_csv_path);
        }
        per_run_csv << "sampler,run,seed,events,attempts,updates,rejects,sampling_time,update_time,runtime,wall_clock,stable,strategy_distribution,stop_reason\n";
    }

    for (std::size_t sampler_idx = 0; sampler_idx < samplers.size(); ++sampler_idx) {
        SimulationConfig cfg = config;
        cfg.sampler_backend = samplers[sampler_idx];
        const bool add_suffix = samplers.size() > 1;
        // Only write per-sampler files if user explicitly provided a base path.
        if (!base_event_log.empty()) {
            cfg.event_log_path = add_suffix_to_path(base_event_log, sampler_tag(cfg.sampler_backend), add_suffix);
        } else {
            cfg.event_log_path.clear();
        }
        if (!base_output.empty()) {
            cfg.output_path = add_suffix_to_path(base_output, sampler_tag(cfg.sampler_backend), add_suffix);
        } else {
            cfg.output_path.clear();
        }

    std::vector<RunStats> records(runs);
    if (runs > 0) {
        const std::size_t worker_count = std::max<std::size_t>(1, std::min<std::size_t>(workers, runs));
        if (worker_count < workers) {
            std::cout << "workers requested: " << workers << ", capped to " << worker_count << " by runs\n";
        }
        std::atomic<std::size_t> next_index{0};
        std::atomic<bool> abort{false};
        std::mutex error_mutex;
        std::exception_ptr error;

            auto worker_fn = [&]() {
                while (true) {
                    const std::size_t idx = next_index.fetch_add(1);
                    if (idx >= runs || abort.load(std::memory_order_relaxed)) {
                        break;
                    }
                    try {
                        const std::uint64_t run_seed = derive_seed(cfg.rng_seed, idx);
                        records[idx] = run_once(cfg, graph, init, idx, run_seed);
                    } catch (...) {
                        abort.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lock(error_mutex);
                        if (!error) {
                            error = std::current_exception();
                        }
                        break;
                    }
                }
            };

            std::vector<std::thread> threads;
            threads.reserve(worker_count);
            for (std::size_t i = 0; i < worker_count; ++i) {
                threads.emplace_back(worker_fn);
            }
            for (auto& thread : threads) {
                thread.join();
            }
            if (error) {
                std::rethrow_exception(error);
            }
        }

        std::size_t total_events = 0;
        std::size_t total_attempts = 0;
        std::size_t total_updates = 0;
        double total_sampling = 0.0;
        double total_update = 0.0;
        double total_runtime = 0.0;
        double total_wall = 0.0;
        double sum_events_sq = 0.0;
        double sum_attempts_sq = 0.0;
        double sum_updates_sq = 0.0;
        double sum_sampling_sq = 0.0;
        double sum_update_sq = 0.0;
        double sum_runtime_sq = 0.0;
        double sum_wall_sq = 0.0;
        double total_rejects = 0.0;
        double sum_rejects_sq = 0.0;
        std::size_t stable_runs = 0;
        std::vector<double> histogram_sum(init.strategy_count, 0.0);

        for (const auto& rs : records) {
            total_events += rs.events;
            total_attempts += rs.attempts;
            total_updates += rs.updates;
            total_sampling += rs.sampling_time;
            total_update += rs.update_time;
            total_runtime += rs.runtime;
            total_wall += rs.wall;
            sum_events_sq += static_cast<double>(rs.events) * static_cast<double>(rs.events);
            sum_attempts_sq += static_cast<double>(rs.attempts) * static_cast<double>(rs.attempts);
            sum_updates_sq += static_cast<double>(rs.updates) * static_cast<double>(rs.updates);
            sum_sampling_sq += rs.sampling_time * rs.sampling_time;
            sum_update_sq += rs.update_time * rs.update_time;
            sum_runtime_sq += rs.runtime * rs.runtime;
            sum_wall_sq += rs.wall * rs.wall;
            const double rejects = static_cast<double>(rs.attempts > rs.updates ? (rs.attempts - rs.updates) : 0);
            total_rejects += rejects;
            sum_rejects_sq += rejects * rejects;
            if (rs.stable_hit) {
                ++stable_runs;
            }
            if (histogram_sum.size() < rs.histogram.size()) {
                histogram_sum.resize(rs.histogram.size(), 0.0);
            }
            for (std::size_t i = 0; i < rs.histogram.size(); ++i) {
                histogram_sum[i] += static_cast<double>(rs.histogram[i]);
            }
        }

        const double run_count = static_cast<double>(records.size());
        const double avg_events = run_count > 0.0 ? static_cast<double>(total_events) / run_count : 0.0;
        const double avg_attempts = run_count > 0.0 ? static_cast<double>(total_attempts) / run_count : 0.0;
        const double avg_updates = run_count > 0.0 ? static_cast<double>(total_updates) / run_count : 0.0;
        const double avg_sampling = run_count > 0.0 ? total_sampling / run_count : 0.0;
        const double avg_update = run_count > 0.0 ? total_update / run_count : 0.0;
        const double avg_runtime = run_count > 0.0 ? total_runtime / run_count : 0.0;
        const double avg_wall = run_count > 0.0 ? total_wall / run_count : 0.0;
        const double avg_rejects = run_count > 0.0 ? total_rejects / run_count : 0.0;
        auto compute_std = [&](double sum, double sum_sq) {
            if (run_count <= 1.0) {
                return 0.0;
            }
            const double mean = sum / run_count;
            double variance = (sum_sq - run_count * mean * mean) / (run_count - 1.0);
            return std::sqrt(std::max(0.0, variance));
        };
        const double std_events = compute_std(static_cast<double>(total_events), sum_events_sq);
        const double std_attempts = compute_std(static_cast<double>(total_attempts), sum_attempts_sq);
        const double std_updates = compute_std(static_cast<double>(total_updates), sum_updates_sq);
        const double std_sampling = compute_std(total_sampling, sum_sampling_sq);
        const double std_update = compute_std(total_update, sum_update_sq);
        const double std_runtime = compute_std(total_runtime, sum_runtime_sq);
        const double std_wall = compute_std(total_wall, sum_wall_sq);
        const double std_rejects = compute_std(total_rejects, sum_rejects_sq);

        auto format_avg_distribution = [&](const std::vector<double>& counts) {
            std::ostringstream oss;
            oss.setf(std::ios::fixed);
            oss << std::setprecision(6);
            const double denom = static_cast<double>(graph.node_count) * run_count;
            for (std::size_t i = 0; i < counts.size(); ++i) {
                if (i > 0) {
                    oss << '|';
                }
                const double fraction = denom > 0.0 ? counts[i] / denom : 0.0;
                oss << 's' << i << ':' << fraction;
            }
            return oss.str();
        };
        const std::string avg_distribution = format_avg_distribution(histogram_sum);

        auto emit_summary = [&](std::ostream& os) {
            const auto flags = os.flags();
            const auto prec = os.precision();
            os << std::fixed << std::setprecision(6);
            os << "Repeated Voter runs\n";
            os << "runs=" << runs << " sampler=" << sampler_name(cfg.sampler_backend)
               << " steps=" << cfg.voter_steps << " workers=" << workers << '\n';
            os << "graph_seed=" << cfg.graph_seed << " base_rng_seed=" << cfg.rng_seed << '\n';
            os << "total_events=" << total_events << " total_attempts=" << total_attempts
               << " total_updates=" << total_updates << '\n';
            os << "total_runtime=" << total_runtime << " total_wall=" << total_wall << '\n';
            os << "avg_events=" << avg_events << " std_events=" << std_events << '\n';
            os << "avg_attempts=" << avg_attempts << " std_attempts=" << std_attempts << '\n';
            os << "avg_updates=" << avg_updates << " std_updates=" << std_updates << '\n';
            os << "avg_rejects=" << avg_rejects << " std_rejects=" << std_rejects << '\n';
            os << "avg_sampling_time=" << avg_sampling << " std_sampling_time=" << std_sampling << '\n';
            os << "avg_update_time=" << avg_update << " std_update_time=" << std_update << '\n';
            os << "avg_runtime=" << avg_runtime << " std_runtime=" << std_runtime << '\n';
            os << "avg_wall=" << avg_wall << " std_wall=" << std_wall << '\n';
            os << "avg_rejects=" << avg_rejects << " std_rejects=" << std_rejects << '\n';
            os << "stable_runs=" << stable_runs << '\n';
            os << "avg_strategy_distribution=" << avg_distribution << '\n';
            os.flags(flags);
            os.precision(prec);
        };

        emit_summary(std::cout);

        if (!cfg.output_path.empty()) {
            ensure_parent_dir(cfg.output_path);
            std::ofstream out(cfg.output_path, std::ios::out | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("failed to open summary output: " + cfg.output_path);
            }
            emit_summary(out);
        }


        if (summary_csv.is_open()) {
            std::ostringstream line;
            // Integer-like fields: runs, counts (mean/std), rejects, stable_runs.
            const auto runs_int = static_cast<std::uint64_t>(run_count);
            const auto events_mean_i = static_cast<std::uint64_t>(std::llround(avg_events));
            const auto events_std_i = static_cast<std::uint64_t>(std::llround(std_events));
            const auto attempts_mean_i = static_cast<std::uint64_t>(std::llround(avg_attempts));
            const auto attempts_std_i = static_cast<std::uint64_t>(std::llround(std_attempts));
            const auto updates_mean_i = static_cast<std::uint64_t>(std::llround(avg_updates));
            const auto updates_std_i = static_cast<std::uint64_t>(std::llround(std_updates));
            const auto rejects_mean_i = static_cast<std::uint64_t>(std::llround(avg_rejects));
            const auto rejects_std_i = static_cast<std::uint64_t>(std::llround(std_rejects));

            line << sampler_tag(cfg.sampler_backend) << ','
                 << runs_int << ',';

            line.setf(std::ios::fixed);
            line << std::setprecision(6)
                 << avg_runtime << ',' << std_runtime << ','
                 << avg_sampling << ',' << std_sampling << ','
                 << avg_update << ',' << std_update << ','
                 << avg_wall << ',' << std_wall << ',';
            line.unsetf(std::ios::floatfield);
            line << stable_runs << ','
                 << avg_distribution << ','
                 << events_mean_i << ',' << events_std_i << ','
                 << attempts_mean_i << ',' << attempts_std_i << ','
                 << updates_mean_i << ',' << updates_std_i << ','
                 << rejects_mean_i << ',' << rejects_std_i;
            summary_csv << line.str() << '\n';
        }
        if (!cfg.event_log_path.empty()) {
            ensure_parent_dir(cfg.event_log_path);
            std::ofstream csv(cfg.event_log_path, std::ios::out | std::ios::trunc);
            if (!csv) {
                throw std::runtime_error("failed to open run log: " + cfg.event_log_path);
            }
            csv << "run,seed,events,attempts,updates,sampling_time,update_time,runtime,wall_clock,stable,strategy_distribution\n";
            for (const RunStats& rs : records) {
                std::ostringstream oss;
                const auto flags = oss.flags();
                const auto prec = oss.precision();
                oss.unsetf(std::ios::floatfield);
                const std::string dist_line = format_strategy_distribution(rs.histogram, graph.node_count);
                oss << rs.run_index << ',' << rs.run_seed << ',' << rs.events << ',' << rs.attempts << ','
                    << rs.updates << ',';
                oss.setf(std::ios::fixed);
                oss << std::setprecision(6)
                    << rs.sampling_time << ',' << rs.update_time << ',' << rs.runtime << ',' << rs.wall << ',';
                oss.unsetf(std::ios::floatfield);
                oss << (rs.stable_hit ? 1 : 0) << ',' << dist_line;
                oss.flags(flags);
                oss.precision(prec);
                csv << oss.str() << '\n';
            }
        }

        if (per_run_csv.is_open()) {
            const auto flags = per_run_csv.flags();
            const auto prec = per_run_csv.precision();
            for (const RunStats& rs : records) {
                const double rejects = static_cast<double>(rs.attempts > rs.updates ? (rs.attempts - rs.updates) : 0);
                const std::string dist_line = format_strategy_distribution(rs.histogram, graph.node_count);
                std::ostringstream oss;
                oss.unsetf(std::ios::floatfield);
                oss << sampler_tag(cfg.sampler_backend) << ',' << rs.run_index << ',' << rs.run_seed << ','
                    << rs.events << ',' << rs.attempts << ',' << rs.updates << ',' << rejects << ',';
                oss.setf(std::ios::fixed);
                oss << std::setprecision(6)
                    << rs.sampling_time << ',' << rs.update_time << ',' << rs.runtime << ',' << rs.wall << ',';
                oss.unsetf(std::ios::floatfield);
                oss << (rs.stable_hit ? 1 : 0) << ',' << dist_line << ',' << stop_reason_name(rs.stop_reason);
                per_run_csv << oss.str() << '\n';
            }
            per_run_csv.flags(flags);
            per_run_csv.precision(prec);
        }
    }

    return 0;
}
