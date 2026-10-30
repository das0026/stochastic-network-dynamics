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
#include "voter/batchUpdate.hpp"
#include "voter/stability.hpp"
#include "voter/samplingUtils.hpp"

namespace {

struct DynamicCounters {
    std::size_t weight_inc{0};
    std::size_t weight_dec{0};
    std::size_t edge_add{0};
    std::size_t edge_del{0};
    voter::Fingerprint trace;
};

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
    DaDiagnostics diagnostics;
    std::size_t run_index{0};
    std::uint64_t run_seed{0};
    voter::StreamSeeds rng_seeds{0};
    std::string initial_weights_hash;
    std::string initial_opinions_hash;
    std::string dynamics_hash;
    std::string final_weights_hash;
    std::vector<EdgeId> sampled_edges;
    std::vector<StrategyId> final_opinions;
    std::size_t events{0};
    std::size_t attempts{0};
    std::size_t updates{0};
    std::size_t steps_executed{0};
    std::size_t sample_calls{0};
    std::size_t candidate_edges{0};
    std::size_t weight_updates{0};
    std::size_t sample_clock_reads{0};
    double sampling_time{0.0};
    double update_time{0.0};
    double runtime{0.0};
    double cpu_sample_time{0.0};
    double cpu_update_time{0.0};
    double cpu_total_time{0.0};
    double cpu_loop_time{0.0};
    bool cpu_timing_enabled{true};
    double wall{0.0};
    std::vector<std::size_t> histogram;
    bool stable_hit{false};
    StopReason stop_reason{StopReason::None};
};

static constexpr const char* kRngRecordColumns =
    "rng_protocol,voter_workload_mode,weights_seed,opinions_seed,sampler_seed,selection_seed,dynamics_seed,"
    "initial_weights_hash,initial_opinions_hash,dynamics_hash,final_weights_hash,voter_execution_mode,voter_sampler_counters";

static void write_rng_record(std::ostream& output, const RunStats& record, const SimulationConfig& config) {
    output << ',' << voter::kRngProtocol << ',' << config.voter_workload_mode
           << ',' << record.rng_seeds.weights << ',' << record.rng_seeds.opinions << ',' << record.rng_seeds.sampler
           << ',' << record.rng_seeds.selection << ',' << record.rng_seeds.dynamics
           << ',' << record.initial_weights_hash << ',' << record.initial_opinions_hash
           << ',' << record.dynamics_hash << ',' << record.final_weights_hash << ',' << config.voter_execution_mode
           << ',' << (config.voter_sampler_counters ? 1 : 0);
}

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
                                  DynamicCounters& dyn,
                                  voter::RandomStream& dynamics_rng) {
    if (proposal_weights.empty()) {
        return;
    }
    const double r = std::max(0.0, config.dynamic_weight_range);
    const std::size_t batch = std::max<std::size_t>(1, config.dynamic_batch_size);
    for (std::size_t k = 0; k < batch; ++k) {
        const std::size_t edge = dynamics_rng.uniform_index(proposal_weights.size());
        const double jitter = (dynamics_rng.uniform_close_open() * 2.0 * r) - r;
        const double factor = 1.0 + jitter;
        const double proposed = proposal_weights[edge] * factor;
        const double next = config.voter_weight_mode == "unbounded" ? proposed : std::max(1e-12, proposed);
        const double adopt = voter_sampling_weight(config, next);
        proposal_weights[edge] = next;
        adopt_probs[edge] = adopt;
        sampler_weights[edge] = adopt;
        dyn.trace.add(edge);
        dyn.trace.add_double(factor);
        dyn.trace.add_double(adopt);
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
                                ISampler* sampler,
                                voter::RandomStream& dynamics_rng,
                                voter::RandomStream& initialization_rng,
                                DynamicCounters& dyn) {
    const std::size_t batch = std::max<std::size_t>(1, config.dynamic_batch_size);
    for (std::size_t k = 0; k < batch; ++k) {
        if (graph.edges.empty()) {
            break;
        }
        const std::size_t idx = dynamics_rng.uniform_index(graph.edges.size());
        dyn.trace.add(idx);
        graph.edges.erase(graph.edges.begin() + idx);
        proposal_weights.erase(proposal_weights.begin() + idx);
        adopt_probs.erase(adopt_probs.begin() + idx);
        sampler_weights.erase(sampler_weights.begin() + idx);
    }
    rebuild_sampling_state(config, graph, proposal_weights, adopt_probs, sampler_weights, incoming, sampler, &initialization_rng);
}

// Add a few random edges and rebuild sampler state.
static void append_edges(GraphInput& graph,
                         std::vector<double>& proposal_weights,
                         std::vector<double>& adopt_probs,
                         std::vector<double>& sampler_weights,
                         std::vector<std::vector<EdgeId>>& incoming,
                         const SimulationConfig& config,
                         ISampler* sampler,
                         voter::RandomStream& dynamics_rng,
                         voter::RandomStream& initialization_rng) {
    const std::size_t batch = std::max<std::size_t>(1, config.dynamic_batch_size);
    if (graph.node_count == 0) {
        return;
    }
    for (std::size_t k = 0; k < batch; ++k) {
        const NodeId source = static_cast<NodeId>(dynamics_rng.uniform_index(graph.node_count));
        const NodeId target = static_cast<NodeId>(dynamics_rng.uniform_index(graph.node_count));
        graph.edges.emplace_back(source, target);
    }
    rebuild_sampling_state(config, graph, proposal_weights, adopt_probs, sampler_weights, incoming, sampler, &initialization_rng);
}

static std::uint64_t derive_seed(std::uint64_t base, std::size_t run_index) {
    std::uint64_t x = base + 0x9e3779b97f4a7c15ull + static_cast<std::uint64_t>(run_index);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x = x ^ (x >> 31);
    return x;
}

template <bool RecordSamples = false>
RunStats run_once(const SimulationConfig& base_config,
                  const GraphInput& graph_base,
                  const InitialState& init_base,
                  std::size_t run_index,
                  std::uint64_t run_seed) {
    SimulationConfig config = base_config;
    validate_voter_options(config);
    const voter::StreamSeeds seeds(run_seed);
    voter::RandomStream initialization_rng(seeds.weights);
    voter::RandomStream selection_rng(seeds.selection);
    voter::RandomStream dynamics_rng(seeds.dynamics);
    const bool fixed_workload = config.voter_workload_mode == "fixed";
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
        std::mt19937_64 init_rng(seeds.opinions);
        std::uniform_int_distribution<std::size_t> dist(0, strategy_types - 1);
        for (std::size_t node = 0; node < strategies.size(); ++node) {
            strategies[node] = static_cast<StrategyId>(dist(init_rng));
        }
    }
    if (!has_custom_strategy && config.initial_strategy_mode == InitialStrategyMode::Ratio
            && !config.initial_strategy_weights.empty()) {
        std::mt19937_64 opinion_rng(seeds.opinions);
        std::discrete_distribution<std::size_t> distribution(config.initial_strategy_weights.begin(),
                                                             config.initial_strategy_weights.end());
        for (StrategyId& opinion : strategies) {
            opinion = static_cast<StrategyId>(distribution(opinion_rng));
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
    rebuild_sampling_arrays(config, graph, proposal_weights, adopt_probs, sampler_weights, &initialization_rng);
    if (fixed_workload && (graph.edges.empty()
            || !std::any_of(sampler_weights.begin(), sampler_weights.end(), [](double weight) { return weight > 0.0; }))) {
        throw std::invalid_argument("fixed Voter workloads require a graph with positive sampling mass");
    }
    std::vector<std::vector<EdgeId>> incoming;
    rebuild_incoming(graph, incoming);

    RunStats rs;
    rs.cpu_timing_enabled = config.cpu_timing;
    if (!config.cpu_timing) {
        rs.cpu_sample_time = std::numeric_limits<double>::quiet_NaN();
        rs.cpu_update_time = std::numeric_limits<double>::quiet_NaN();
    }
    rs.run_index = run_index + 1;
    rs.run_seed = run_seed;
    rs.rng_seeds = seeds;
    voter::Fingerprint weights_fingerprint;
    for (double weight : sampler_weights) {
        weights_fingerprint.add_double(weight);
    }
    rs.initial_weights_hash = weights_fingerprint.str();
    voter::Fingerprint opinions_fingerprint;
    for (StrategyId opinion : strategies) {
        opinions_fingerprint.add(opinion);
    }
    rs.initial_opinions_hash = opinions_fingerprint.str();
    rs.histogram = histogram;
    DynamicCounters dyn_counts;

    Random::seed(seeds.sampler);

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
            if (config.da_diagnostics) {
                alias.set_diagnostics(&rs.diagnostics);
            }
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
    if (sampler) {
        sampler->set_collect_counters(config.voter_sampler_counters);
    }

    const std::size_t steps = config.voter_steps > 0 ? config.voter_steps : 1000;
    const std::size_t desired_batch = config.update_mode == UpdateMode::KSync
                                          ? std::max<std::size_t>(1, config.k_sync_events)
                                          : 1;
    StrategyStabilityTracker stability(config.stable_window, config.stable_delta, histogram.size(), graph.node_count);
    bool absorbed = is_absorbed_histogram(histogram, graph.node_count);
    if (absorbed && !fixed_workload) {
        rs.stop_reason = StopReason::Absorbed;
    }
    using clock = std::chrono::steady_clock;
    const bool per_draw_timing = config.voter_sample_timing == "per-draw";
    const bool staged = config.voter_execution_mode == "staged";
    const double cpu_loop_start = worker_cpu::seconds();
    auto start = clock::now();
    voter::OpinionBatch opinion_batch(graph.node_count, desired_batch);
    std::vector<EdgeId> staged_edges;
    if (staged) {
        staged_edges.reserve(desired_batch);
    }

    for (std::size_t step = 0; step < steps; ++step) {
        if (absorbed && !fixed_workload) {
            break;
        }
        if (config.da_diagnostics && config.sampler_backend == SamplerBackend::DynamicAlias) {
            alias.observe_diagnostics();
        }
        ++rs.steps_executed;
        opinion_batch.clear();
        staged_edges.clear();
        std::size_t candidates = 0;
        const double batch_cpu_start = per_draw_timing ? 0.0 : worker_cpu::read(config.cpu_timing);
        const auto batch_start = per_draw_timing ? clock::time_point{} : clock::now();
        auto sample_edge = [&]() {
            EdgeId edge;
            if (per_draw_timing) {
                const double cpu_sample_start = worker_cpu::read(config.cpu_timing);
                const auto sample_start = clock::now();
                edge = use_naive_sampler ? sample_naive_edge(graph, incoming, config.edge_prob_mode) : sampler->sample();
                const auto sample_end = clock::now();
                const double cpu_sample_end = worker_cpu::read(config.cpu_timing);
                rs.sample_clock_reads += 2;
                rs.cpu_sample_time += cpu_sample_end - cpu_sample_start;
                rs.sampling_time += std::chrono::duration<double>(sample_end - sample_start).count();
            } else {
                edge = use_naive_sampler ? sample_naive_edge(graph, incoming, config.edge_prob_mode) : sampler->sample();
            }
            ++rs.sample_calls;
            if constexpr (RecordSamples) {
                rs.sampled_edges.push_back(edge);
            }
            return edge;
        };
        auto merge_edge = [&](EdgeId edge) {
            const auto endpoints = graph.edges[edge];
            opinion_batch.add(endpoints.second, strategies[endpoints.first], [&selection_rng](std::size_t count) {
                return selection_rng.uniform_index(count);
            });
        };
        if (staged && !use_naive_sampler) {
            bool exhausted = false;
            while (staged_edges.size() < desired_batch && !exhausted) {
                const std::size_t first_new = staged_edges.size();
                const std::size_t remaining = desired_batch - first_new;
                for (std::size_t draw = 0; draw < remaining; ++draw) {
                    const EdgeId edge = sample_edge();
                    if (edge == kInvalidEdge || edge >= graph.edges.size()) {
                        if (fixed_workload) {
                            throw std::runtime_error("sampler returned an invalid edge during a fixed Voter workload");
                        }
                        exhausted = true;
                        break;
                    }
                    staged_edges.push_back(edge);
                }
                std::size_t valid_size = first_new;
                for (std::size_t index = first_new; index < staged_edges.size(); ++index) {
                    const EdgeId edge = staged_edges[index];
                    ++rs.attempts;
                    if (edge >= adopt_probs.size() || adopt_probs[edge] <= 0.0) {
                        if (fixed_workload) {
                            throw std::runtime_error("sampler returned a zero-weight edge during a fixed Voter workload");
                        }
                        continue;
                    }
                    staged_edges[valid_size++] = edge;
                }
                staged_edges.resize(valid_size);
            }
            rs.candidate_edges += staged_edges.size();
        } else {
            while (candidates < desired_batch) {
                const EdgeId edge = sample_edge();
                if (edge == kInvalidEdge || edge >= graph.edges.size()) {
                    if (fixed_workload) {
                        throw std::runtime_error("sampler returned an invalid edge during a fixed Voter workload");
                    }
                    break;
                }
                ++rs.attempts;
                const double adopt_p = edge < adopt_probs.size() ? adopt_probs[edge] : 0.0;
                if (use_naive_sampler) {
                    if (adopt_p <= 0.0 || Random::uniform_close_open() >= adopt_p) {
                        continue;
                    }
                } else if (adopt_p <= 0.0) {
                    if (fixed_workload) {
                        throw std::runtime_error("sampler returned a zero-weight edge during a fixed Voter workload");
                    }
                    continue;
                }
                ++candidates;
                ++rs.candidate_edges;
                if (staged) {
                    staged_edges.push_back(edge);
                } else {
                    merge_edge(edge);
                }
            }
        }
        if (!per_draw_timing) {
            const auto batch_end = clock::now();
            const double batch_cpu_end = worker_cpu::read(config.cpu_timing);
            rs.sample_clock_reads += 2;
            rs.cpu_sample_time += batch_cpu_end - batch_cpu_start;
            rs.sampling_time += std::chrono::duration<double>(batch_end - batch_start).count();
        }
        if (staged) {
            for (EdgeId edge : staged_edges) {
                merge_edge(edge);
            }
        }
        opinion_batch.apply(strategies, histogram);
        rs.events += opinion_batch.size();
        rs.updates += opinion_batch.size();
        absorbed = is_absorbed_histogram(histogram, graph.node_count);
        if (absorbed && !fixed_workload) {
            rs.stop_reason = StopReason::Absorbed;
        }
        const bool trigger_dynamics = config.dynamic_prob > 0.0 && dynamics_rng.uniform_close_open() < config.dynamic_prob;
        dyn_counts.trace.add(step);
        dyn_counts.trace.add(trigger_dynamics ? 1 : 0);
        if (trigger_dynamics) {
            const double cpu_update_start = worker_cpu::read(config.cpu_timing);
            const auto dyn_start = clock::now();
            if (config.dynamic_mode == "weights" || config.dynamic_mode == "all") {
                apply_weight_dynamics(config,
                                      proposal_weights,
                                      adopt_probs,
                                      sampler_weights,
                                      use_naive_sampler ? nullptr : sampler,
                                      dyn_counts,
                                      dynamics_rng);
            } else if (config.dynamic_mode == "edges" || config.dynamic_mode == "all") {
                apply_edge_dynamics(config,
                                    graph,
                                    proposal_weights,
                                    adopt_probs,
                                    sampler_weights,
                                    incoming,
                                    use_naive_sampler ? nullptr : sampler,
                                    dynamics_rng,
                                    initialization_rng,
                                    dyn_counts);
            }
            const auto dyn_end = clock::now();
            const double cpu_update_end = worker_cpu::read(config.cpu_timing);
            rs.cpu_update_time += cpu_update_end - cpu_update_start;
            rs.update_time += std::chrono::duration<double>(dyn_end - dyn_start).count();
        }
        if (absorbed && !fixed_workload) {
            break;
        }
        if (!fixed_workload && !rs.stable_hit && stability.enabled() && stability.push(histogram)) {
            rs.stable_hit = true;
            rs.stop_reason = StopReason::Stable;
            break;
        }
    }
    auto end = clock::now();
    rs.cpu_loop_time = worker_cpu::seconds() - cpu_loop_start;
    rs.wall = std::chrono::duration<double>(end - start).count();
    rs.runtime = rs.sampling_time + rs.update_time;
    rs.cpu_total_time = rs.cpu_sample_time + rs.cpu_update_time;
    rs.weight_updates = dyn_counts.weight_inc + dyn_counts.weight_dec;
    rs.dynamics_hash = dyn_counts.trace.str();
    voter::Fingerprint final_weights_fingerprint;
    for (double weight : sampler_weights) {
        final_weights_fingerprint.add_double(weight);
    }
    rs.final_weights_hash = final_weights_fingerprint.str();
    if constexpr (RecordSamples) {
        rs.final_opinions = strategies;
    }
    rs.histogram = histogram;
    if (rs.stop_reason == StopReason::None) {
        rs.stop_reason = StopReason::MaxSteps;
    }
    return rs;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--build-info") {
        da_precision::write_build_info(std::cout);
        return 0;
    }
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
    for (SamplerBackend backend : samplers) {
        SimulationConfig checked = config;
        checked.sampler_backend = backend;
        validate_voter_options(checked);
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
        summary_csv << "sampler,runs,cpu_loop_mean,cpu_loop_std,"
                    << "cpu_total_mean,cpu_total_std,cpu_sample_mean,cpu_sample_std,cpu_update_time_mean,cpu_update_time_std,"
                    << "runtime_mean,runtime_std,sampling_time_mean,sampling_time_std,update_time_mean,update_time_std,wall_time_mean,wall_time_std,stable_runs,strategy_mean,"
                    << "events_mean,events_std,attempts_mean,attempts_std,updates_mean,updates_std,rejects_mean,rejects_std,"
                    << "cpu_timing_enabled,batch_rule,steps_executed_mean,sample_calls_mean,candidate_edges_mean,weight_updates_mean,"
                    << "voter_weight_mode,sampling_timing_scope,sample_clock_reads_mean,rng_protocol,voter_workload_mode,voter_execution_mode,voter_sampler_counters\n";
    }
    if (!per_run_csv_path.empty()) {
        ensure_parent_dir(per_run_csv_path);
        per_run_csv.open(per_run_csv_path, std::ios::out | std::ios::trunc);
        if (!per_run_csv) {
            throw std::runtime_error("failed to open per-run csv: " + per_run_csv_path);
        }
        per_run_csv << "sampler,run,seed,cpu_total_time,cpu_sample_time,cpu_update_time,cpu_loop_time,cpu_timing_enabled,"
                    << "events,attempts,updates,rejects,sampling_time,update_time,runtime,wall_clock,stable,strategy_distribution,stop_reason,"
                    << "batch_rule,steps_executed,sample_calls,candidate_edges,weight_updates,"
                    << "voter_weight_mode,sampling_timing_scope,sample_clock_reads," << kRngRecordColumns << '\n';
    }

    std::ofstream diagnostics_csv;
    if (config.da_diagnostics) {
        const std::string diagnostics_base = !summary_csv_path.empty() ? summary_csv_path
                                             : !per_run_csv_path.empty() ? per_run_csv_path
                                             : !base_output.empty() ? base_output
                                             : "result/aligned_da_icde27/voter/summary.csv";
        const std::string diagnostics_path = diagnostics_base + ".da_diagnostics.csv";
        ensure_parent_dir(diagnostics_path);
        diagnostics_csv.open(diagnostics_path);
        if (!diagnostics_csv) {
            throw std::runtime_error("failed to open DA diagnostics CSV: " + diagnostics_path);
        }
        write_da_diagnostics_header(diagnostics_csv);
        std::cout << "DA diagnostics: " << diagnostics_path << '\n';
    }

    for (std::size_t sampler_idx = 0; sampler_idx < samplers.size(); ++sampler_idx) {
        SimulationConfig cfg = config;
        const char* sampling_scope = voter::sampling_timing_scope(cfg.voter_sample_timing == "per-draw",
                                                                cfg.voter_execution_mode == "staged");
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
        std::size_t total_steps_executed = 0;
        std::size_t total_sample_calls = 0;
        std::size_t total_candidate_edges = 0;
        std::size_t total_weight_updates = 0;
        std::size_t total_sample_clock_reads = 0;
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

        std::vector<double> cpu_totals;
        std::vector<double> cpu_samples;
        std::vector<double> cpu_updates;
        std::vector<double> cpu_loops;
        for (const auto& rs : records) {
            cpu_totals.push_back(rs.cpu_total_time);
            cpu_samples.push_back(rs.cpu_sample_time);
            cpu_updates.push_back(rs.cpu_update_time);
            cpu_loops.push_back(rs.cpu_loop_time);
            total_events += rs.events;
            total_attempts += rs.attempts;
            total_updates += rs.updates;
            total_steps_executed += rs.steps_executed;
            total_sample_calls += rs.sample_calls;
            total_candidate_edges += rs.candidate_edges;
            total_weight_updates += rs.weight_updates;
            total_sample_clock_reads += rs.sample_clock_reads;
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
        const auto cpu_total_stats = worker_cpu::statistics(cpu_totals);
        const auto cpu_sample_stats = worker_cpu::statistics(cpu_samples);
        const auto cpu_update_stats = worker_cpu::statistics(cpu_updates);
        const auto cpu_loop_stats = worker_cpu::statistics(cpu_loops);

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
            os << "da_diagnostics=" << (cfg.da_diagnostics ? 1 : 0) << '\n';
            os << "batch_rule=" << voter::kBatchRule << '\n';
            os << "voter_weight_mode=" << cfg.voter_weight_mode << " sampling_timing_scope=" << sampling_scope << '\n';
            os << "rng_protocol=" << voter::kRngProtocol << " voter_workload_mode=" << cfg.voter_workload_mode << '\n';
            os << "voter_execution_mode=" << cfg.voter_execution_mode << '\n';
            os << "voter_sampler_counters=" << (cfg.voter_sampler_counters ? 1 : 0) << '\n';
            os << "total_steps_executed=" << total_steps_executed << " total_sample_calls=" << total_sample_calls
               << " total_candidate_edges=" << total_candidate_edges << " total_weight_updates=" << total_weight_updates << '\n';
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

        if (diagnostics_csv.is_open() && cfg.sampler_backend == SamplerBackend::DynamicAlias) {
            for (const auto& record : records) {
                write_da_diagnostics_row(diagnostics_csv, record.run_index, record.run_seed, record.run_seed,
                                         record.diagnostics, record.sampling_time, record.update_time);
            }
        }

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
                 << cpu_loop_stats.mean << ',' << cpu_loop_stats.stddev << ','
                 << cpu_total_stats.mean << ',' << cpu_total_stats.stddev << ','
                 << cpu_sample_stats.mean << ',' << cpu_sample_stats.stddev << ','
                 << cpu_update_stats.mean << ',' << cpu_update_stats.stddev << ','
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
                 << rejects_mean_i << ',' << rejects_std_i << ',' << (cfg.cpu_timing ? 1 : 0)
                 << ',' << voter::kBatchRule << std::fixed << std::setprecision(6)
                 << ',' << (run_count > 0.0 ? total_steps_executed / run_count : 0.0)
                 << ',' << (run_count > 0.0 ? total_sample_calls / run_count : 0.0)
                 << ',' << (run_count > 0.0 ? total_candidate_edges / run_count : 0.0)
                 << ',' << (run_count > 0.0 ? total_weight_updates / run_count : 0.0)
                 << ',' << cfg.voter_weight_mode << ',' << sampling_scope
                 << ',' << (run_count > 0.0 ? total_sample_clock_reads / run_count : 0.0)
                 << ',' << voter::kRngProtocol << ',' << cfg.voter_workload_mode << ',' << cfg.voter_execution_mode
                 << ',' << (cfg.voter_sampler_counters ? 1 : 0);
            summary_csv << line.str() << '\n';
        }
        if (!cfg.event_log_path.empty()) {
            ensure_parent_dir(cfg.event_log_path);
            std::ofstream csv(cfg.event_log_path, std::ios::out | std::ios::trunc);
            if (!csv) {
                throw std::runtime_error("failed to open run log: " + cfg.event_log_path);
            }
            csv << "run,seed,cpu_total_time,cpu_sample_time,cpu_update_time,cpu_loop_time,cpu_timing_enabled,"
                << "events,attempts,updates,sampling_time,update_time,runtime,wall_clock,stable,strategy_distribution,"
                << "batch_rule,steps_executed,sample_calls,candidate_edges,weight_updates,"
                << "voter_weight_mode,sampling_timing_scope,sample_clock_reads," << kRngRecordColumns << '\n';
            for (const RunStats& rs : records) {
                std::ostringstream oss;
                const auto flags = oss.flags();
                const auto prec = oss.precision();
                oss.unsetf(std::ios::floatfield);
                const std::string dist_line = format_strategy_distribution(rs.histogram, graph.node_count);
                oss << rs.run_index << ',' << rs.run_seed << ',' << std::setprecision(17)
                    << rs.cpu_total_time << ',' << rs.cpu_sample_time << ',' << rs.cpu_update_time << ','
                    << rs.cpu_loop_time << ','
                    << (rs.cpu_timing_enabled ? 1 : 0) << ',' << rs.events << ',' << rs.attempts << ','
                    << rs.updates << ',';
                oss.setf(std::ios::fixed);
                oss << std::setprecision(6)
                    << rs.sampling_time << ',' << rs.update_time << ',' << rs.runtime << ',' << rs.wall << ',';
                oss.unsetf(std::ios::floatfield);
                oss << (rs.stable_hit ? 1 : 0) << ',' << dist_line << ',' << voter::kBatchRule
                    << ',' << rs.steps_executed << ',' << rs.sample_calls << ',' << rs.candidate_edges << ',' << rs.weight_updates
                    << ',' << cfg.voter_weight_mode << ',' << sampling_scope << ',' << rs.sample_clock_reads;
                write_rng_record(oss, rs, cfg);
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
                    << std::setprecision(17) << rs.cpu_total_time << ',' << rs.cpu_sample_time << ','
                    << rs.cpu_update_time << ',' << rs.cpu_loop_time << ',' << (rs.cpu_timing_enabled ? 1 : 0) << ','
                    << rs.events << ',' << rs.attempts << ',' << rs.updates << ',' << rejects << ',';
                oss.setf(std::ios::fixed);
                oss << std::setprecision(6)
                    << rs.sampling_time << ',' << rs.update_time << ',' << rs.runtime << ',' << rs.wall << ',';
                oss.unsetf(std::ios::floatfield);
                oss << (rs.stable_hit ? 1 : 0) << ',' << dist_line << ',' << stop_reason_name(rs.stop_reason)
                    << ',' << voter::kBatchRule << ',' << rs.steps_executed << ',' << rs.sample_calls
                    << ',' << rs.candidate_edges << ',' << rs.weight_updates
                    << ',' << cfg.voter_weight_mode << ',' << sampling_scope << ',' << rs.sample_clock_reads;
                write_rng_record(oss, rs, cfg);
                per_run_csv << oss.str() << '\n';
            }
            per_run_csv.flags(flags);
            per_run_csv.precision(prec);
        }
    }

    return 0;
}
