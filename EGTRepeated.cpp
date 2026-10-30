#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <direct.h>
#endif
#include <sys/stat.h>
#include <sys/types.h>

#include "egt/IOcontroller.hpp"
#include "egt/alg.h"
#include "egt/argument.hpp"
#include "egt/simulationState.hpp"
#include "egt/statsCollector.hpp"
#include "egt/logging.hpp"
#include "samplers/random.hpp"
#include "samplers/samplingBaseline.hpp"
#include "samplers/samplingDynamicAlias.hpp"
#include "samplers/samplingExistingMethods.hpp"

namespace {

struct RepeatedOptions {
    std::size_t runs{1000};
    std::vector<SamplerBackend> samplers;
    std::uint64_t base_seed{42};
    std::string per_run_csv;
    std::string summary_csv;
    double confidence{0.95};
    std::size_t workers{1};
};

struct ParsedCLI {
    RepeatedOptions options;
    std::vector<char*> forwarded;
};

struct SeedPair {
    std::uint64_t init_seed{0};
    std::uint64_t sim_seed{0};
};

constexpr std::size_t kStopReasonCount = static_cast<std::size_t>(StopReason::Error) + 1;

// Map StopReason to a dense index for counters.
inline std::size_t stop_reason_index(StopReason reason) {
    return static_cast<std::size_t>(reason);
}

// Compute normalized strategy ratios from absolute counts.
inline std::vector<double> compute_ratios(const std::vector<std::size_t>& hist,
                                          std::size_t node_count) {
    std::vector<double> ratios(hist.size(), 0.0);
    if (node_count == 0 || hist.empty()) {
        return ratios;
    }
    for (std::size_t i = 0; i < hist.size(); ++i) {
        ratios[i] = static_cast<double>(hist[i]) / static_cast<double>(node_count);
    }
    return ratios;
}

// Format ratios as s0:x|s1:y strings for CSV/logging.
inline std::string format_ratio_vector(const std::vector<double>& ratios) {
    if (ratios.empty()) {
        return "";
    }
    std::ostringstream out;
    for (std::size_t i = 0; i < ratios.size(); ++i) {
        if (i > 0) {
            out << '|';
        }
        out << 's' << i << ':' << ratios[i];
    }
    return out.str();
}

enum class AbsorbClass {
    AllZero,
    AllOne,
    MonoOther,
    Mixed,
    Active,
    Unknown
};

struct RunRecord {
    DaDiagnostics diagnostics;
    std::size_t run_index{0};
    std::uint64_t init_seed{0};
    std::uint64_t sim_seed{0};
    SamplerBackend backend{SamplerBackend::Fenwick};
    UpdateMode update_mode{UpdateMode::AsyncSingle};
    std::size_t k_sync_events{1};
    AbsorbClass absorb{AbsorbClass::Unknown};
    StopReason stop_reason{StopReason::None};
    double wall_seconds{0.0};
    std::uint64_t events{0};
    std::uint64_t attempts{0};
    std::uint64_t steps{0};
    double avg_attempts{0.0};
    double accept_ratio{0.0};
    double sampling_time{0.0};
    double update_time{0.0};
    double runtime{0.0};
    double cpu_sample_time{0.0};
    double cpu_update_time{0.0};
    double cpu_total_time{0.0};
    double cpu_loop_time{0.0};
    bool cpu_timing_enabled{true};
    bool event_timing_enabled{false};
    bool sampler_counters{false};
    bool invariants{false};
    std::string rng_protocol;
    std::uint64_t dynamics_seed{0};
    std::string initial_state_hash;
    std::string initial_rates_hash;
    std::string final_state_hash;
    std::string final_rates_hash;
    egt::Workload workload;
    std::vector<double> strategy_ratios;
};

struct SeriesStats {
    double mean{0.0};
    double median{0.0};
    double stddev{0.0};
};

struct BackendSummary {
    SamplerBackend backend;
    UpdateMode update_mode{UpdateMode::AsyncSingle};
    std::size_t k_sync_events{1};
    std::size_t runs{0};
    std::size_t count_all0{0};
    std::size_t count_all1{0};
    std::size_t count_other{0};
    double pi_all1{0.0};
    double ci_low{0.0};
    double ci_high{0.0};
    SeriesStats wall;
    SeriesStats attempts;
    SeriesStats accepted;
    SeriesStats rejects;
    SeriesStats events;
    SeriesStats steps;
    SeriesStats avg_attempts;
    SeriesStats accept_ratio;
    SeriesStats sampling_time;
    SeriesStats update_time;
    SeriesStats runtime;
    worker_cpu::Statistics cpu_sample_time;
    worker_cpu::Statistics cpu_update_time;
    worker_cpu::Statistics cpu_total_time;
    worker_cpu::Statistics cpu_loop_time;
    bool cpu_timing_enabled{true};
    bool event_timing_enabled{false};
    bool sampler_counters{false};
    bool invariants{false};
    std::string rng_protocol;
    std::array<double, egt::kWorkloadFields.size()> workload_means{};
    std::vector<double> avg_strategy_share;
    std::vector<std::size_t> stop_reason_counts;
};

// Clamp helper: keeps `value` within [lo, hi].
template <typename T>
T clamp_value(T value, T lo, T hi) {
    return std::min(std::max(value, lo), hi);
}

// Lowercase conversion used by CLI parsing.
std::string to_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

// Parse textual booleans (0/1, yes/no, true/false).
bool parse_bool(const std::string& flag, const std::string& value) {
    const std::string lower = to_lower(value);
    if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
        return true;
    }
    if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
        return false;
    }
    throw std::runtime_error("invalid boolean for " + flag + ": " + value);
}

// Map string token to sampler backend.
SamplerBackend parse_sampler_backend(const std::string& token) {
    const std::string lower = to_lower(token);
    if (lower == "rejection") return SamplerBackend::Rejection;
    if (lower == "fenwick") return SamplerBackend::Fenwick;
    if (lower == "alias") return SamplerBackend::DynamicAlias;
    if (lower == "pa") return SamplerBackend::ProposalArray;
    if (lower == "pa*" || lower == "pa_star" || lower == "pa-star") return SamplerBackend::ProposalArrayStar;
    if (lower == "bus") return SamplerBackend::BUS;
    if (lower == "ft") return SamplerBackend::FT;
    if (lower == "ft_exact" || lower == "ft-exact") return SamplerBackend::FTExact;
    throw std::runtime_error("unknown sampler: " + token +
                             " (supported: rejection,fenwick,alias,pa,pa*,bus,ft,ft_exact)");
}

// Split comma-separated sampler list.
std::vector<SamplerBackend> parse_sampler_list(const std::string& value) {
    std::vector<SamplerBackend> out;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::size_t end = (comma == std::string::npos) ? value.size() : comma;
        if (end > start) {
            const std::string token = value.substr(start, end - start);
            out.push_back(parse_sampler_backend(token));
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

// Portable recursive mkdir; best-effort.
void make_directories(const std::string& dir) {
    if (dir.empty() || dir == "." || dir == "/") {
        return;
    }
#ifdef _WIN32
    if (_mkdir(dir.c_str()) == 0) {
        return;
    }
    if (errno == EEXIST) {
        return;
    }
    if (errno == ENOENT) {
        const std::size_t pos = dir.find_last_of("/\\");
        if (pos != std::string::npos) {
            make_directories(dir.substr(0, pos));
            _mkdir(dir.c_str());
        }
    }
#else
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
#endif
}

// Ensure the parent directory for `path` exists.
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

// SplitMix64 integer hash (Steele & Vigna) for deterministic seed mixing.
std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Dense ID used for deterministic seeding.
int backend_id(SamplerBackend backend) {
    switch (backend) {
        case SamplerBackend::Rejection: return 0;
        case SamplerBackend::Fenwick: return 2;
        case SamplerBackend::DynamicAlias: return 3;
        case SamplerBackend::ProposalArray: return 5;
        case SamplerBackend::ProposalArrayStar: return 6;
        case SamplerBackend::BUS: return 7;
        case SamplerBackend::FT: return 8;
        case SamplerBackend::FTExact: return 9;
    }
    return 10;
}

// Deterministically derive init/sim seeds for a backend/run pairing.
SeedPair derive_seeds(std::uint64_t base_seed, std::size_t run_index, int backend_id, bool independent) {
    const std::uint64_t run_component = static_cast<std::uint64_t>(run_index + 1);
    const std::uint64_t backend_component = static_cast<std::uint64_t>(backend_id + 1);

    const std::uint64_t init_mix = base_seed ^ (0x9e3779b97f4a7c15ull * run_component);
    const std::uint64_t sim_mix = base_seed ^ (0xbf58476d1ce4e5b9ull * run_component)
                                ^ (independent ? 0 : 0x94d049bb133111ebull * backend_component);

    SeedPair seeds;
    seeds.init_seed = splitmix64(init_mix);
    seeds.sim_seed = splitmix64(sim_mix);
    return seeds;
}

// Human-readable backend labels for logs/CSV.
const char* backend_name(SamplerBackend backend) {
    switch (backend) {
        case SamplerBackend::Rejection: return "Rejection";
        case SamplerBackend::Fenwick: return "Fenwick";
        case SamplerBackend::DynamicAlias: return "Alias";
        case SamplerBackend::ProposalArray: return "PA";
        case SamplerBackend::ProposalArrayStar: return "PA*";
        case SamplerBackend::BUS: return "BUS";
        case SamplerBackend::FT: return "FT";
        case SamplerBackend::FTExact: return "FTExact";
    }
    return "Unknown";
}

// Text labels for absorbing classes.
const char* absorb_name(AbsorbClass cls) {
    switch (cls) {
        case AbsorbClass::AllZero: return "all0";
        case AbsorbClass::AllOne: return "all1";
        case AbsorbClass::MonoOther: return "mono_other";
        case AbsorbClass::Mixed: return "mixed";
        case AbsorbClass::Active: return "active";
        case AbsorbClass::Unknown: return "unknown";
    }
    return "unknown";
}

// Inspect the final state and classify the absorbing basin (all-0/1/etc).
AbsorbClass classify_absorbing(const SimulationState& state) {
    if (state.has_active_edges()) {
        return AbsorbClass::Active;
    }
    const auto& pop = state.strategy_population();
    std::size_t nonzero = 0;
    std::size_t last_idx = 0;
    std::size_t total = 0;
    for (std::size_t idx = 0; idx < pop.size(); ++idx) {
        total += pop[idx];
        if (pop[idx] > 0) {
            ++nonzero;
            last_idx = idx;
        }
    }
    if (total == 0 || nonzero == 0) {
        return AbsorbClass::Unknown;
    }
    if (nonzero == 1) {
        if (last_idx == 0) {
            return AbsorbClass::AllZero;
        }
        if (last_idx == 1) {
            return AbsorbClass::AllOne;
        }
        return AbsorbClass::MonoOther;
    }
    return AbsorbClass::Mixed;
}

// Fast approximation of the inverse standard-normal CDF (Acklam's method).
double normal_quantile(double p) {
    constexpr double a1 = -3.969683028665376e+01;
    constexpr double a2 = 2.209460984245205e+02;
    constexpr double a3 = -2.759285104469687e+02;
    constexpr double a4 = 1.383577518672690e+02;
    constexpr double a5 = -3.066479806614716e+01;
    constexpr double a6 = 2.506628277459239e+00;

    constexpr double b1 = -5.447609879822406e+01;
    constexpr double b2 = 1.615858368580409e+02;
    constexpr double b3 = -1.556989798598866e+02;
    constexpr double b4 = 6.680131188771972e+01;
    constexpr double b5 = -1.328068155288572e+01;

    constexpr double c1 = -7.784894002430293e-03;
    constexpr double c2 = -3.223964580411365e-01;
    constexpr double c3 = -2.400758277161838e+00;
    constexpr double c4 = -2.549732539343734e+00;
    constexpr double c5 = 4.374664141464968e+00;
    constexpr double c6 = 2.938163982698783e+00;

    constexpr double d1 = 7.784695709041462e-03;
    constexpr double d2 = 3.224671290700398e-01;
    constexpr double d3 = 2.445134137142996e+00;
    constexpr double d4 = 3.754408661907416e+00;

    const double plow = 0.02425;
    const double phigh = 1.0 - plow;

    const double clamped = clamp_value(p, std::numeric_limits<double>::min(), 1.0 - std::numeric_limits<double>::epsilon());
    double q = 0.0;
    if (clamped < plow) {
        q = std::sqrt(-2.0 * std::log(clamped));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (clamped > phigh) {
        q = std::sqrt(-2.0 * std::log(1.0 - clamped));
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    q = clamped - 0.5;
    const double r = q * q;
    return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
           (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
}

// Wilson score interval for Bernoulli proportion at confidence level `confidence`.
std::pair<double, double> wilson_interval(std::size_t success, std::size_t total, double confidence) {
    if (total == 0) {
        return {0.0, 0.0};
    }
    const double alpha = 0.5 * (1.0 + confidence);
    const double z = normal_quantile(alpha);
    const double n = static_cast<double>(total);
    const double phat = static_cast<double>(success) / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double center = (phat + z2 / (2.0 * n)) / denom;
    const double radius = z * std::sqrt((phat * (1.0 - phat) / n) + (z2 / (4.0 * n * n))) / denom;
    return {std::max(0.0, center - radius), std::min(1.0, center + radius)};
}

// Compute mean/median/stddev for a numeric series (sample variance).
SeriesStats summarize_series(const std::vector<double>& data) {
    SeriesStats stats;
    if (data.empty()) {
        return stats;
    }
    if (std::any_of(data.begin(), data.end(), [](double value) { return !std::isfinite(value); })) {
        stats.mean = stats.median = stats.stddev = std::numeric_limits<double>::quiet_NaN();
        return stats;
    }
    const double n = static_cast<double>(data.size());
    stats.mean = std::accumulate(data.begin(), data.end(), 0.0) / n;

    if (data.size() == 1) {
        stats.median = data.front();
        stats.stddev = 0.0;
        return stats;
    }

    std::vector<double> sorted = data;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.size() % 2 == 0) {
        const std::size_t upper = sorted.size() / 2;
        const std::size_t lower = upper - 1;
        stats.median = 0.5 * (sorted[lower] + sorted[upper]);
    } else {
        stats.median = sorted[sorted.size() / 2];
    }

    double variance = 0.0;
    for (double value : data) {
        const double diff = value - stats.mean;
        variance += diff * diff;
    }
    variance /= (n - 1.0);
    stats.stddev = std::sqrt(std::max(0.0, variance));
    return stats;
}

// Parse CLI flags specific to repeated runs while forwarding the rest to SimulationConfig.
ParsedCLI parse_repeated_cli(int argc, char** argv) {
    ParsedCLI parsed;
    parsed.forwarded.reserve(static_cast<std::size_t>(argc));
    parsed.forwarded.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + name);
            }
            ++i;
            return argv[i];
        };

        if (arg == "--runs") {
            parsed.options.runs = static_cast<std::size_t>(std::stoull(require_value("--runs")));
            continue;
        }
        if (arg == "--samplers") {
            parsed.options.samplers = parse_sampler_list(require_value("--samplers"));
            continue;
        }
        if (arg == "--sampler") {
            throw std::runtime_error("--sampler was removed; use --samplers instead");
        }
        if (arg == "--base_seed") {
            parsed.options.base_seed = std::stoull(require_value("--base_seed"));
            continue;
        }
        if (arg == "--per_run_csv") {
            parsed.options.per_run_csv = require_value("--per_run_csv");
            continue;
        }
        if (arg == "--summary_csv") {
            parsed.options.summary_csv = require_value("--summary_csv");
            continue;
        }
        if (arg == "--confidence") {
            parsed.options.confidence = std::stod(require_value("--confidence"));
            continue;
        }
        if (arg == "--workers") {
            const long value = std::stol(require_value("--workers"));
            parsed.options.workers = static_cast<std::size_t>(std::max<long>(1, value));
            continue;
        }
        if (arg == "--disable_mutations") {
            throw std::runtime_error("--disable_mutations was removed; use --mutation-rate instead");
        }
        if (arg == "--disable_weight_perturb") {
            throw std::runtime_error("--disable_weight_perturb was removed; use --weight-perturb-prob instead");
        }
        if (arg == "--force_no_weak_stop") {
            throw std::runtime_error("--force_no_weak_stop was removed; use --weak-stop/--weak-rate instead");
        }
        if (arg == "--event_logging") {
            throw std::runtime_error("--event_logging was removed; repeated runs only support summary/per-run CSV");
        }
        if (arg == "--alias_health_dump") {
            throw std::runtime_error("--alias_health_dump was removed");
        }
        if (arg == "--rejection-max-attempts") {
            throw std::runtime_error("--rejection-max-attempts was removed from repeated runs");
        }

        parsed.forwarded.push_back(argv[i]);
    }

    parsed.options.confidence = clamp_value(parsed.options.confidence, 0.5, 0.999999);
    if (parsed.forwarded.empty()) {
        parsed.forwarded.push_back(argv[0]);
    }
    return parsed;
}

// Default sampler list when user did not provide --samplers.
std::vector<SamplerBackend> default_samplers() {
    return {SamplerBackend::Rejection,
            SamplerBackend::Fenwick,
            SamplerBackend::DynamicAlias,
            SamplerBackend::ProposalArray,
            SamplerBackend::ProposalArrayStar,
            SamplerBackend::BUS,
            SamplerBackend::FT,
            SamplerBackend::FTExact};
}

// Run a single trial for the requested backend and return its per-run metrics.
RunRecord execute_run(std::size_t run_index,
                      SamplerBackend backend,
                      const SimulationConfig& base_config,
                      const RepeatedOptions& options,
                      const GraphInput* cached_graph) {
    SimulationConfig config = base_config;
    config.sampler_backend = backend;
    config.output_path.clear();
    config.event_log_path.clear();
    config.command_log_path.clear();
    config.stop_log_path.clear();
    config.profile.enabled = false;

    const SeedPair seeds = derive_seeds(options.base_seed, run_index, backend_id(backend), config.egt_rng_mode == "independent");
    config.egt_stream_seed = seeds.sim_seed;
    config.rng_seed = static_cast<std::uint32_t>(seeds.init_seed & 0xffffffffu);
    config.graph_seed = seeds.init_seed;
    Random::seed(static_cast<std::uint32_t>(seeds.sim_seed & 0xffffffffu));

    IOController io;
    const GraphInput* graph_ptr = cached_graph;
    GraphInput owned_graph;
    if (!graph_ptr) {
        owned_graph = io.load_graph(config);
        graph_ptr = &owned_graph;
    }
    InitialState init = io.load_initial_state(config, graph_ptr->node_count);

    SimulationState state;
    state.configure(init,
                    graph_ptr->edges,
                    config.beta,
                    config.selection_mode,
                    config.utility_aggregation,
                    config.utility_transform,
                    config.sigma_rule);

    StatsCollector stats;
    stats.reset();
    std::string validation_error;
    if (!state.validate(&validation_error)) {
        throw std::runtime_error("SimulationState validation failed: " + validation_error);
    }
    state.initialize_cache();
    stats.set_beta_effective(state.sigma_beta());

    auto fingerprints = [&state]() {
        egt::Fingerprint strategies;
        egt::Fingerprint rates;
        for (NodeId node = 0; node < state.graph().node_count(); ++node) {
            strategies.add(static_cast<std::uint64_t>(state.graph().strategy(node)));
        }
        for (double rate : state.edge_rates()) {
            rates.add_double(rate);
        }
        return std::make_pair(strategies.str(), rates.str());
    };
    const auto initial_fingerprints = fingerprints();

    FenwickSampler fenwick;
    DynamicAliasSampler alias;
    DaDiagnostics diagnostics;
    proposal_array::ProposalArraySampler pa_sampler;
    proposal_array::ProposalArrayStarSampler pa_star_sampler;
    bus_zhang::BucketSampler bus_sampler;
    ft_matias::FTSampler ft_sampler;
    ft_matias::FTExactSampler ft_exact_sampler;
    ISampler* sampler = nullptr;

    if (backend == SamplerBackend::Rejection) {
        run_event_loop_naive(config, state, stats);
    } else {
        switch (backend) {
            case SamplerBackend::Fenwick:
                fenwick.build(state.edge_rates());
                sampler = &fenwick;
                break;
            case SamplerBackend::DynamicAlias:
                if (config.da_diagnostics) {
                    alias.set_diagnostics(&diagnostics);
                }
                alias.build(state.edge_rates());
                sampler = &alias;
                break;
            case SamplerBackend::ProposalArray:
                pa_sampler.build(state.edge_rates());
                sampler = &pa_sampler;
                break;
            case SamplerBackend::ProposalArrayStar:
                pa_star_sampler.build(state.edge_rates());
                sampler = &pa_star_sampler;
                break;
            case SamplerBackend::BUS:
                bus_sampler.build(state.edge_rates());
                sampler = &bus_sampler;
                break;
            case SamplerBackend::FT:
                ft_sampler.build(state.edge_rates());
                sampler = &ft_sampler;
                break;
            case SamplerBackend::FTExact:
                ft_exact_sampler.build(state.edge_rates());
                sampler = &ft_exact_sampler;
                break;
        }

        sampler->set_collect_counters(config.egt_sampler_counters);
        run_event_loop(config, state, *sampler, stats);
    }

    RunRecord record;
    record.diagnostics = diagnostics;
    record.run_index = run_index;
    record.backend = backend;
    record.init_seed = seeds.init_seed;
    record.sim_seed = seeds.sim_seed;
    record.update_mode = config.update_mode;
    record.k_sync_events = config.k_sync_events;
    record.absorb = classify_absorbing(state);
    const SimulationStats& snapshot = stats.snapshot();
    record.stop_reason = snapshot.stop_reason;
    record.wall_seconds = snapshot.wall_clock_seconds;
    record.events = snapshot.total_events;
    record.attempts = snapshot.total_attempts;
    record.avg_attempts = snapshot.average_attempts;
    record.accept_ratio = snapshot.acceptance_rate;
    record.steps = snapshot.total_steps;
    record.sampling_time = snapshot.sampling_time_seconds;
    record.update_time = snapshot.update_time_seconds;
    record.runtime = snapshot.runtime_seconds;
    record.cpu_sample_time = snapshot.cpu_sample_time_seconds;
    record.cpu_update_time = snapshot.cpu_update_time_seconds;
    record.cpu_total_time = snapshot.cpu_total_time_seconds;
    record.cpu_loop_time = snapshot.cpu_loop_time_seconds;
    record.cpu_timing_enabled = snapshot.cpu_timing_enabled;
    record.event_timing_enabled = config.egt_event_timing;
    record.sampler_counters = config.egt_sampler_counters;
    record.invariants = config.enable_asserts;
    record.rng_protocol = egt::rng_protocol(config.egt_rng_mode);
    record.dynamics_seed = config.egt_rng_mode == "independent" ? egt::dynamics_seed(seeds.sim_seed) : 0;
    record.initial_state_hash = initial_fingerprints.first;
    record.initial_rates_hash = initial_fingerprints.second;
    const auto final_fingerprints = fingerprints();
    record.final_state_hash = final_fingerprints.first;
    record.final_rates_hash = final_fingerprints.second;
    record.workload = stats.egt_workload();
    record.strategy_ratios = compute_ratios(snapshot.strategy_histogram, snapshot.node_count);

    return record;
}

// Execute `runs` trials for a backend, potentially in parallel, collecting RunRecord data.
std::vector<RunRecord> run_backend(const SimulationConfig& base_config,
                                   SamplerBackend backend,
                                   const RepeatedOptions& options,
                                   const GraphInput* cached_graph) {
    std::vector<RunRecord> results(options.runs);
    if (options.runs == 0) {
        return results;
    }

    std::atomic<std::size_t> next_index{0};
    std::atomic<bool> abort{false};
    std::mutex error_mutex;
    std::exception_ptr error;

    const std::size_t worker_count = std::max<std::size_t>(1, std::min<std::size_t>(options.workers, options.runs));

    auto worker = [&]() {
        while (true) {
            const std::size_t index = next_index.fetch_add(1);
            if (index >= options.runs || abort.load(std::memory_order_relaxed)) {
                break;
            }
            try {
                results[index] = execute_run(index, backend, base_config, options, cached_graph);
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
        threads.emplace_back(worker);
    }
    for (auto& thread : threads) {
        thread.join();
    }

    if (error) {
        std::rethrow_exception(error);
    }
    return results;
}

// Aggregate absorption frequencies and runtime stats for one backend.
BackendSummary summarize_backend(const std::vector<RunRecord>& runs, SamplerBackend backend, double confidence) {
    BackendSummary summary{};
    summary.backend = backend;
    summary.runs = runs.size();
    if (runs.empty()) {
        return summary;
    }
    summary.update_mode = runs.front().update_mode;
    summary.k_sync_events = runs.front().k_sync_events;
    summary.avg_strategy_share.assign(runs.front().strategy_ratios.size(), 0.0);
    summary.stop_reason_counts.assign(kStopReasonCount, 0);

    std::vector<double> wall_values;
    std::vector<double> attempt_values;
    std::vector<double> reject_values;
    std::vector<double> accept_values_run;
    std::vector<double> event_values;
    std::vector<double> step_values;
    std::vector<double> avg_attempt_values;
    std::vector<double> accept_values;
    std::vector<double> sampling_values;
    std::vector<double> update_values;
    std::vector<double> runtime_values;
    std::vector<double> cpu_sample_values;
    std::vector<double> cpu_update_values;
    std::vector<double> cpu_total_values;
    std::vector<double> cpu_loop_values;
    wall_values.reserve(runs.size());
    attempt_values.reserve(runs.size());
    reject_values.reserve(runs.size());
    accept_values_run.reserve(runs.size());
    event_values.reserve(runs.size());
    step_values.reserve(runs.size());
    avg_attempt_values.reserve(runs.size());
    accept_values.reserve(runs.size());
    sampling_values.reserve(runs.size());
    update_values.reserve(runs.size());
    runtime_values.reserve(runs.size());

    for (const RunRecord& run : runs) {
        const auto workload = run.workload.values();
        for (std::size_t index = 0; index < workload.size(); ++index) {
            summary.workload_means[index] += static_cast<double>(workload[index]) / static_cast<double>(runs.size());
        }
        if (run.absorb == AbsorbClass::AllZero) {
            ++summary.count_all0;
        } else if (run.absorb == AbsorbClass::AllOne) {
            ++summary.count_all1;
        } else {
            ++summary.count_other;
        }
        wall_values.push_back(run.wall_seconds);
        attempt_values.push_back(static_cast<double>(run.attempts));
        const double accepts = static_cast<double>(run.events);
        const double rejects = static_cast<double>(run.attempts > run.events ? (run.attempts - run.events) : 0);
        accept_values_run.push_back(accepts);
        reject_values.push_back(rejects);
        event_values.push_back(static_cast<double>(run.events));
        step_values.push_back(static_cast<double>(run.steps));
        avg_attempt_values.push_back(run.avg_attempts);
        accept_values.push_back(run.accept_ratio);
        sampling_values.push_back(run.sampling_time);
        update_values.push_back(run.update_time);
        runtime_values.push_back(run.runtime);
        cpu_sample_values.push_back(run.cpu_sample_time);
        cpu_update_values.push_back(run.cpu_update_time);
        cpu_total_values.push_back(run.cpu_total_time);
        cpu_loop_values.push_back(run.cpu_loop_time);
        const std::size_t idx = stop_reason_index(run.stop_reason);
        if (idx < summary.stop_reason_counts.size()) {
            summary.stop_reason_counts[idx] += 1;
        }
        if (!run.strategy_ratios.empty()) {
            if (summary.avg_strategy_share.size() < run.strategy_ratios.size()) {
                summary.avg_strategy_share.resize(run.strategy_ratios.size(), 0.0);
            }
            for (std::size_t i = 0; i < run.strategy_ratios.size(); ++i) {
                summary.avg_strategy_share[i] += run.strategy_ratios[i];
            }
        }
    }

    summary.pi_all1 = static_cast<double>(summary.count_all1) / static_cast<double>(runs.size());
    const auto ci = wilson_interval(summary.count_all1, runs.size(), confidence);
    summary.ci_low = ci.first;
    summary.ci_high = ci.second;

    summary.wall = summarize_series(wall_values);
    summary.attempts = summarize_series(attempt_values);
    summary.accepted = summarize_series(accept_values_run);
    summary.rejects = summarize_series(reject_values);
    summary.events = summarize_series(event_values);
    summary.steps = summarize_series(step_values);
    summary.avg_attempts = summarize_series(avg_attempt_values);
    summary.accept_ratio = summarize_series(accept_values);
    summary.sampling_time = summarize_series(sampling_values);
    summary.update_time = summarize_series(update_values);
    summary.runtime = summarize_series(runtime_values);
    summary.cpu_sample_time = worker_cpu::statistics(cpu_sample_values);
    summary.cpu_update_time = worker_cpu::statistics(cpu_update_values);
    summary.cpu_total_time = worker_cpu::statistics(cpu_total_values);
    summary.cpu_loop_time = worker_cpu::statistics(cpu_loop_values);
    summary.cpu_timing_enabled = runs.front().cpu_timing_enabled;
    summary.event_timing_enabled = runs.front().event_timing_enabled;
    summary.sampler_counters = runs.front().sampler_counters;
    summary.invariants = runs.front().invariants;
    summary.rng_protocol = runs.front().rng_protocol;
    if (!summary.avg_strategy_share.empty() && summary.runs > 0) {
        for (double& value : summary.avg_strategy_share) {
            value /= static_cast<double>(summary.runs);
        }
    }
    return summary;
}

// Emit per-run metrics in the requested CSV schema.
void write_per_run_csv(std::ofstream& out, const std::vector<RunRecord>& runs) {
    const auto flags = out.flags();
    const auto prec = out.precision();
    out << std::fixed << std::setprecision(6);
    for (const RunRecord& run : runs) {
        out << run.run_index << ','
            << run.init_seed << ','
            << run.sim_seed << ','
            << backend_name(run.backend) << ','
            << std::setprecision(17) << run.cpu_total_time << ',' << run.cpu_sample_time << ','
            << run.cpu_update_time << ',' << run.cpu_loop_time << ',' << (run.cpu_timing_enabled ? 1 : 0) << ',' << std::setprecision(6)
            << (run.update_mode == UpdateMode::KSync ? "ksync" : "async") << ','
            << run.k_sync_events << ','
            << absorb_name(run.absorb) << ','
            << run.wall_seconds << ','
            << static_cast<unsigned long long>(run.events) << ','
            << static_cast<unsigned long long>(run.attempts) << ','
            << static_cast<unsigned long long>(run.steps) << ','
            << run.avg_attempts << ','
            << run.accept_ratio << ','
            << run.sampling_time << ','
            << run.update_time << ','
            << run.runtime << ','
            << stop_reason_name(run.stop_reason) << ','
            << format_ratio_vector(run.strategy_ratios) << ','
            << run.rng_protocol << ',' << run.dynamics_seed << ','
            << run.initial_state_hash << ',' << run.initial_rates_hash << ','
            << run.final_state_hash << ',' << run.final_rates_hash << ','
            << run.event_timing_enabled << ',' << run.sampler_counters << ',' << run.invariants;
        for (auto count : run.workload.values()) {
            out << ',' << count;
        }
        out << '\n';
    }
    out.flags(flags);
    out.precision(prec);
}

// Emit one aggregated summary row for a backend.
void write_summary_csv(std::ofstream& out, const BackendSummary& summary) {
    const auto flags = out.flags();
    const auto prec = out.precision();
    const auto as_count = [](double value) -> long long {
        return static_cast<long long>(std::llround(value));
    };
    out << backend_name(summary.backend) << ','
        << std::fixed << std::setprecision(6)
        << summary.cpu_loop_time.mean << ',' << summary.cpu_loop_time.stddev << ','
        << summary.cpu_total_time.mean << ',' << summary.cpu_total_time.stddev << ','
        << summary.cpu_sample_time.mean << ',' << summary.cpu_sample_time.stddev << ','
        << summary.cpu_update_time.mean << ',' << summary.cpu_update_time.stddev << ','
        << summary.runtime.mean << ','
        << summary.runtime.stddev << ','
        << summary.sampling_time.mean << ','
        << summary.sampling_time.stddev << ','
        << summary.update_time.mean << ','
        << summary.update_time.stddev << ','
        << summary.wall.mean << ','
        << summary.wall.stddev << ','
        << (summary.update_mode == UpdateMode::KSync ? "ksync" : "async") << ','
        << summary.k_sync_events << ','
        << summary.runs << ','
        << summary.count_all0 << ','
        << summary.count_all1 << ','
        << summary.count_other << ','
        << summary.pi_all1 << ','
        << summary.ci_low << ','
        << summary.ci_high << ','
        << as_count(summary.attempts.mean) << ','
        << as_count(summary.attempts.stddev) << ','
        << as_count(summary.accepted.mean) << ','
        << as_count(summary.accepted.stddev) << ','
        << as_count(summary.rejects.mean) << ','
        << as_count(summary.rejects.stddev) << ','
        << as_count(summary.events.mean) << ','
        << as_count(summary.steps.mean) << ','
        << summary.avg_attempts.mean << ','
        << summary.accept_ratio.mean << ','
        << format_ratio_vector(summary.avg_strategy_share) << ',';
    std::ostringstream reason_stream;
    for (std::size_t i = 0; i < summary.stop_reason_counts.size(); ++i) {
        if (i > 0) {
            reason_stream << '|';
        }
        reason_stream << stop_reason_name(static_cast<StopReason>(i))
                      << ':' << summary.stop_reason_counts[i];
    }
    out << reason_stream.str() << ','
        << (summary.cpu_timing_enabled ? 1 : 0) << ',' << summary.rng_protocol << ','
        << summary.event_timing_enabled << ',' << summary.sampler_counters << ',' << summary.invariants;
    for (double count : summary.workload_means) {
        out << ',' << count;
    }
    out << '\n';
    out.flags(flags);
    out.precision(prec);
}

// Pretty-print backend aggregates to stdout for quick inspection.
void print_backend_summary(const BackendSummary& summary, double confidence) {
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();
    std::cout << std::fixed << std::setprecision(6);
    const auto as_count = [](double value) -> long long {
        return static_cast<long long>(std::llround(value));
    };

std::cout << "\nBackend: " << backend_name(summary.backend) << '\n';
    std::cout << "  mode=" << (summary.update_mode == UpdateMode::KSync ? "k-sync" : "async");
    if (summary.update_mode == UpdateMode::KSync) {
        std::cout << " (k=" << summary.k_sync_events << ")";
    }
    std::cout << '\n';
    std::cout << "  runs=" << summary.runs << " all0=" << summary.count_all0 << " all1=" << summary.count_all1
              << " other=" << summary.count_other << '\n';
    std::cout << "  pi(all1)=" << summary.pi_all1 << " CI" << confidence * 100.0
              << "%=[" << summary.ci_low << ", " << summary.ci_high << "]\n";
    std::cout << "  wall_sec mean=" << summary.wall.mean
              << " std=" << summary.wall.stddev << '\n';
    std::cout << "  attempts mean=" << as_count(summary.attempts.mean)
              << " std=" << as_count(summary.attempts.stddev) << '\n';
    std::cout << "  accepted mean=" << as_count(summary.accepted.mean)
              << " std=" << as_count(summary.accepted.stddev) << '\n';
    std::cout << "  rejects mean=" << as_count(summary.rejects.mean)
              << " std=" << as_count(summary.rejects.stddev) << '\n';
    std::cout << "  events mean=" << as_count(summary.events.mean)
              << " std=" << as_count(summary.events.stddev) << '\n';
    std::cout << "  steps mean=" << as_count(summary.steps.mean)
              << " std=" << as_count(summary.steps.stddev) << '\n';
    std::cout << "  avg_attempts mean=" << summary.avg_attempts.mean
              << " std=" << summary.avg_attempts.stddev << '\n';
    std::cout << "  accept_ratio mean=" << summary.accept_ratio.mean
              << " std=" << summary.accept_ratio.stddev << '\n';
    std::cout << "  sampling_time mean=" << summary.sampling_time.mean
              << " std=" << summary.sampling_time.stddev << '\n';
    std::cout << "  update_time mean=" << summary.update_time.mean
              << " std=" << summary.update_time.stddev << '\n';
    std::cout << "  runtime_total mean=" << summary.runtime.mean
              << " std=" << summary.runtime.stddev << '\n';
    const std::string strategy_line = format_ratio_vector(summary.avg_strategy_share);
    if (!strategy_line.empty()) {
        std::cout << "  strategy_mean=" << strategy_line << '\n';
    }
    if (!summary.stop_reason_counts.empty()) {
        std::cout << "  stop_reason_counts=";
        for (std::size_t i = 0; i < summary.stop_reason_counts.size(); ++i) {
            if (i > 0) {
                std::cout << '|';
            }
            std::cout << stop_reason_name(static_cast<StopReason>(i))
                      << ':' << summary.stop_reason_counts[i];
        }
        std::cout << '\n';
    }

    std::cout.flags(flags);
    std::cout.precision(precision);
}

} // namespace

// Entry point: parse CLI, run requested backends, dump summaries/CSVs.
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--build-info") {
        da_precision::write_build_info(std::cout);
        return 0;
    }
    try {
        std::vector<std::string> original_argv(argv, argv + argc);
        ParsedCLI parsed = parse_repeated_cli(argc, argv);
        if (parsed.forwarded.empty()) {
            parsed.forwarded.push_back(argv[0]);
        }
        SimulationConfig base_config = parse_arguments(static_cast<int>(parsed.forwarded.size()), parsed.forwarded.data());
        // EGT uses influence graphs: edge u->v means v may imitate u.
        // The simulation expects learner->model edges, so invert at load time.
        base_config.invert_graph = true;

        IOController io;
        std::optional<GraphInput> cached_graph;
        if (!base_config.graph_path.empty()) {
            cached_graph = io.load_graph(base_config);
        }

        auto ensure_auto_beta = [&](const GraphInput& graph) {
            if (base_config.beta_mode != BetaMode::Auto || base_config.beta_auto_computed) {
                return;
            }
            InitialState preview_init = io.load_initial_state(base_config, graph.node_count);
            base_config.beta = compute_auto_beta(graph,
                                                 preview_init.payoff,
                                                 base_config.utility_aggregation,
                                                 base_config.utility_transform,
                                                 base_config.sigma_rule);
            base_config.beta_auto_computed = true;
        };
        if (base_config.beta_mode == BetaMode::Auto) {
            if (cached_graph) {
                ensure_auto_beta(*cached_graph);
            } else {
                GraphInput temp_graph = io.load_graph(base_config);
                ensure_auto_beta(temp_graph);
            }
        }

        const std::vector<SamplerBackend> backends = parsed.options.samplers.empty()
                                                    ? default_samplers()
                                                    : parsed.options.samplers;
        if (backends.empty()) {
            std::cerr << "No backends selected.\n";
            return 1;
        }

        std::ofstream per_run_csv;
        std::string per_run_path = parsed.options.per_run_csv;
        if (per_run_path.empty() && backends.size() > 1) {
            per_run_path = "result/repeated/egt_per_run.csv";
        }
        if (!per_run_path.empty()) {
            ensure_parent_dir(per_run_path);
            per_run_csv.open(per_run_path, std::ios::out | std::ios::trunc);
            if (!per_run_csv) {
                throw std::runtime_error("failed to open per_run_csv: " + per_run_path);
            }
            per_run_csv << "run,init_seed,sim_seed,backend,cpu_total_time,cpu_sample_time,cpu_update_time,cpu_loop_time,cpu_timing_enabled,"
                        << "update_mode,k_sync,absorb,wall_sec,events,attempts,steps,avg_attempts_per_event,accept_ratio,sampling_time,update_time,runtime,stop_reason,strategy_distribution,"
                        << "rng_protocol,dynamics_seed,initial_state_hash,initial_rates_hash,final_state_hash,final_rates_hash,"
                        << "egt_event_timing_enabled,egt_sampler_counters,egt_invariants";
            for (const char* field : egt::kWorkloadFields) {
                per_run_csv << ',' << field;
            }
            per_run_csv << '\n';
        }

        std::ofstream summary_csv;
        std::string summary_path = parsed.options.summary_csv;
        if (summary_path.empty() && backends.size() > 1) {
            summary_path = "result/repeated/egt_summary.csv";
        }
        if (!summary_path.empty()) {
            ensure_parent_dir(summary_path);
            summary_csv.open(summary_path, std::ios::out | std::ios::trunc);
            if (!summary_csv) {
                throw std::runtime_error("failed to open summary_csv: " + summary_path);
            }
            summary_csv << "backend,cpu_loop_mean,cpu_loop_std,cpu_total_mean,cpu_total_std,cpu_sample_mean,cpu_sample_std,cpu_update_time_mean,cpu_update_time_std,"
                        << "runtime_mean,runtime_std,"
                        << "sampling_time_mean,sampling_time_std,"
                        << "update_time_mean,update_time_std,"
                        << "wall_time_mean,wall_time_std,"
                        << "update_mode,k_sync,runs,all0,all1,other,pi_all1,ci_low,ci_high,"
                        << "attempts_mean,attempts_std,accepted_mean,accepted_std,rejects_mean,rejects_std,"
                        << "events_mean,steps_mean,avg_attempts_mean,accept_ratio_mean,strategy_mean,stop_reason_counts,"
                        << "cpu_timing_enabled,rng_protocol,egt_event_timing_enabled,egt_sampler_counters,egt_invariants";
            for (const char* field : egt::kWorkloadFields) {
                summary_csv << ',' << field << "_mean";
            }
            summary_csv << '\n';
        }

        std::ofstream diagnostics_csv;
        if (base_config.da_diagnostics) {
            const std::string diagnostics_base = !summary_path.empty() ? summary_path
                                                 : !per_run_path.empty() ? per_run_path
                                                 : "result/aligned_da_icde27/egt/summary.csv";
            const std::string diagnostics_path = diagnostics_base + ".da_diagnostics.csv";
            ensure_parent_dir(diagnostics_path);
            diagnostics_csv.open(diagnostics_path);
            if (!diagnostics_csv) {
                throw std::runtime_error("failed to open DA diagnostics CSV: " + diagnostics_path);
            }
            write_da_diagnostics_header(diagnostics_csv);
            std::cout << "DA diagnostics: " << diagnostics_path << '\n';
        }

        std::cout << "Repeated EGT runs\n";
        std::cout << "  da_diagnostics: " << (base_config.da_diagnostics ? 1 : 0) << '\n';
        const std::size_t effective_workers = std::max<std::size_t>(1, std::min<std::size_t>(parsed.options.workers, parsed.options.runs));
        if (effective_workers < parsed.options.workers) {
            std::cout << "  workers: " << parsed.options.workers << " (capped to " << effective_workers << " by runs)\n";
        } else {
            std::cout << "  workers: " << parsed.options.workers << '\n';
        }
        std::cout << "  runs: " << parsed.options.runs << '\n';
        std::cout << "  confidence: " << parsed.options.confidence << '\n';

        for (SamplerBackend backend : backends) {
            auto results = run_backend(base_config,
                                      backend,
                                      parsed.options,
                                      cached_graph ? &*cached_graph : nullptr);
            const BackendSummary summary = summarize_backend(results, backend, parsed.options.confidence);
            if (diagnostics_csv.is_open() && backend == SamplerBackend::DynamicAlias) {
                for (const auto& record : results) {
                    write_da_diagnostics_row(diagnostics_csv, record.run_index + 1, record.init_seed, record.sim_seed,
                                             record.diagnostics, record.sampling_time, record.update_time);
                }
            }
            print_backend_summary(summary, parsed.options.confidence);

            if (per_run_csv.is_open()) {
                write_per_run_csv(per_run_csv, results);
            }
            if (summary_csv.is_open()) {
                write_summary_csv(summary_csv, summary);
            }
            if (!base_config.stop_log_path.empty()) {
                std::ofstream stop_out(base_config.stop_log_path, std::ios::out | std::ios::app);
                if (!stop_out) {
                    throw std::runtime_error("failed to open stop log: " + base_config.stop_log_path);
                }
                stop_out << "backend=" << backend_name(summary.backend) << '\n';
                stop_out << "stop_reason_counts=";
                for (std::size_t i = 0; i < summary.stop_reason_counts.size(); ++i) {
                    if (i > 0) {
                        stop_out << '|';
                    }
                    stop_out << stop_reason_name(static_cast<StopReason>(i))
                             << ':' << summary.stop_reason_counts[i];
                }
                stop_out << '\n';
                stop_out << "strategy_mean="
                         << format_ratio_vector(summary.avg_strategy_share) << '\n';
                stop_out << "\n";
            }
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }
}
