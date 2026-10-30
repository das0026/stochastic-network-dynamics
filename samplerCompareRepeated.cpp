#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <sys/stat.h>
#include <sys/types.h>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <type_traits>
#include <stdexcept>
#include <exception>
#include <cerrno>
#include <ctime>
#include <system_error>
#include <functional>
#include <utility>

#include "samplers/random.hpp"
#include "samplers/samplingBaseline.hpp"
#include "samplers/samplingDynamicAlias.hpp"
#include "samplers/samplingExistingMethods.hpp"
#include "samplers/workerCpuTime.hpp"

namespace {

double thread_cpu_seconds() {
    return worker_cpu::seconds();
}

struct Config {
    std::size_t draws{10000};
    std::size_t cycles{100000};
    std::size_t updates_per_cycle{1};
    std::size_t items{100000};
    double update_range{0.5};
    double quantize{0.0};
    double hot_fraction{0.0};
    double hot_probability{0.0};
    double zipf_s{0.0};
    std::size_t batch{1};
    std::uint64_t init_seed{0}; // 0 => use timestamp per run
    std::string init_mode{"powerlaw"};
    double init_mean{2.0};
    double init_std{1.5};
    double init_exponential_mean{1.0};
    double init_zipf_s{1.0};
    double init_hot_fraction{0.1};
    double init_hot_base{10.0};
    double init_cold_base{1.0};
    double init_jitter{0.5};
    bool init_normalize{true};
    bool da_diagnostics{false};
    std::uint64_t init_weight_seed{0};
    double init_power_alpha{3.0};
    double init_power_min{1e-6};
    double init_power_max{1e6};
    std::size_t runs{60};
    std::size_t workers{1};
    std::string sampler_list; // comma-separated; empty => all
    std::string output_path{"result/aligned_da_icde27/sampling/sampler_compare_summary.csv"};
};

// Lightweight CLI parsers reused from samplerCompare.
std::size_t parse_size_flag(int argc, char** argv, std::string_view flag, std::size_t fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == flag) {
            try {
                return static_cast<std::size_t>(std::stoull(argv[i + 1]));
            } catch (...) {
                std::cerr << "Warning: invalid value for " << flag << ", using default.\n";
                return fallback;
            }
        }
    }
    return fallback;
}

double parse_double_flag(int argc, char** argv, std::string_view flag, double fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == flag) {
            try {
                return std::stod(argv[i + 1]);
            } catch (...) {
                std::cerr << "Warning: invalid value for " << flag << ", using default.\n";
                return fallback;
            }
        }
    }
    return fallback;
}

std::uint64_t parse_uint64_flag(int argc, char** argv, std::string_view flag, std::uint64_t fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == flag) {
            try {
                return std::stoull(argv[i + 1]);
            } catch (...) {
                std::cerr << "Warning: invalid value for " << flag << ", using default.\n";
                return fallback;
            }
        }
    }
    return fallback;
}

std::string parse_string_flag(int argc, char** argv, std::string_view flag, const std::string& fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string_view(argv[i]) == flag) {
            return argv[i + 1];
        }
    }
    return fallback;
}

bool parse_bool_flag(int argc, char** argv, std::string_view flag, bool fallback) {
    const std::size_t value = parse_size_flag(argc, argv, flag, fallback ? 1 : 0);
    return value != 0;
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int argument = 1; argument < argc; ++argument) {
        if (std::string_view(argv[argument]) == "--alias-max-retries") {
            throw std::invalid_argument("--alias-max-retries is no longer supported; DA retries until acceptance");
        }
        if (std::string_view(argv[argument]) == "--da-diagnostics") {
            if (argument + 1 >= argc) {
                throw std::invalid_argument("missing value for --da-diagnostics");
            }
            cfg.da_diagnostics = parse_da_diagnostics(argv[++argument]);
        } else if (std::string_view(argv[argument]) == "--init-exponential-mean") {
            if (argument + 1 >= argc) {
                throw std::invalid_argument("missing value for --init-exponential-mean");
            }
            const std::string value = argv[++argument];
            std::size_t consumed = 0;
            cfg.init_exponential_mean = std::stod(value, &consumed);
            if (consumed != value.size()) {
                throw std::invalid_argument("invalid value for --init-exponential-mean");
            }
        }
    }
    cfg.draws = parse_size_flag(argc, argv, "--draws", cfg.draws);
    cfg.cycles = parse_size_flag(argc, argv, "--cycles", cfg.cycles);
    cfg.updates_per_cycle = parse_size_flag(argc, argv, "--updates-per-cycle", cfg.updates_per_cycle);
    cfg.items = parse_size_flag(argc, argv, "--items", cfg.items);
    cfg.update_range = parse_double_flag(argc, argv, "--update-range", cfg.update_range);
    cfg.quantize = std::max(0.0, parse_double_flag(argc, argv, "--quantize", cfg.quantize));
    cfg.hot_fraction = std::clamp(parse_double_flag(argc, argv, "--hot-fraction", cfg.hot_fraction), 0.0, 1.0);
    cfg.hot_probability = std::clamp(parse_double_flag(argc, argv, "--hot-prob", cfg.hot_probability), 0.0, 1.0);
    cfg.zipf_s = std::max(0.0, parse_double_flag(argc, argv, "--zipf-s", cfg.zipf_s));
    cfg.batch = std::max<std::size_t>(1, parse_size_flag(argc, argv, "--batch", cfg.batch));
    cfg.init_seed = parse_uint64_flag(argc, argv, "--init-seed", cfg.init_seed);
    cfg.init_mode = parse_string_flag(argc, argv, "--init-weights", cfg.init_mode);
    cfg.init_mean = parse_double_flag(argc, argv, "--init-mean", cfg.init_mean);
    cfg.init_std = parse_double_flag(argc, argv, "--init-std", cfg.init_std);
    cfg.init_zipf_s = parse_double_flag(argc, argv, "--init-zipf-s", cfg.init_zipf_s);
    cfg.init_hot_fraction = clamp(parse_double_flag(argc, argv, "--init-hot-fraction", cfg.init_hot_fraction), 0.0, 1.0);
    cfg.init_hot_base = parse_double_flag(argc, argv, "--init-hot-base", cfg.init_hot_base);
    cfg.init_cold_base = parse_double_flag(argc, argv, "--init-code-base", cfg.init_cold_base);
    cfg.init_cold_base = parse_double_flag(argc, argv, "--init-cold-base", cfg.init_cold_base);
    cfg.init_jitter = clamp(parse_double_flag(argc, argv, "--init-jitter", cfg.init_jitter), 0.0, 1.0);
    cfg.init_normalize = parse_bool_flag(argc, argv, "--init-normalize", cfg.init_normalize ? 1 : 0);
    cfg.init_weight_seed = parse_uint64_flag(argc, argv, "--init-weight-seed", cfg.init_weight_seed);
    cfg.init_power_alpha = parse_double_flag(argc, argv, "--init-power-alpha", cfg.init_power_alpha);
    cfg.init_power_min = parse_double_flag(argc, argv, "--init-power-min", cfg.init_power_min);
    cfg.init_power_max = parse_double_flag(argc, argv, "--init-power-max", cfg.init_power_max);
    cfg.runs = std::max<std::size_t>(1, parse_size_flag(argc, argv, "--runs", cfg.runs));
    cfg.workers = std::max<std::size_t>(1, parse_size_flag(argc, argv, "--workers", cfg.workers));
    cfg.output_path = parse_string_flag(argc, argv, "--output", cfg.output_path);
    cfg.sampler_list = parse_string_flag(argc, argv, "--samplers", cfg.sampler_list);
    if (cfg.items == 0 || !std::isfinite(cfg.update_range) || cfg.update_range < 0.0 || cfg.update_range >= 1.0) {
        throw std::invalid_argument("--items must be positive and --update-range must be in [0, 1)");
    }
    if (!std::isfinite(cfg.quantize) || cfg.quantize > cfg.update_range) {
        throw std::invalid_argument("--quantize must not exceed the multiplicative update range");
    }
    if (!std::isfinite(cfg.init_std) || cfg.init_std < 0.0 || !std::isfinite(cfg.init_mean)) {
        throw std::invalid_argument("Normal parameters must be finite and the standard deviation nonnegative");
    }
    if (!std::isfinite(cfg.init_exponential_mean) || cfg.init_exponential_mean <= 0.0 ||
        !std::isfinite(1.0 / cfg.init_exponential_mean)) {
        throw std::invalid_argument("Exponential mean and its reciprocal must be finite and positive");
    }
    if (!std::isfinite(cfg.init_hot_base) || !std::isfinite(cfg.init_cold_base) ||
        cfg.init_hot_base <= 0.0 || cfg.init_cold_base <= 0.0 ||
        !std::isfinite(cfg.init_power_alpha) || cfg.init_power_alpha <= 1.0 ||
        !std::isfinite(cfg.init_power_min) || !std::isfinite(cfg.init_power_max) ||
        cfg.init_power_min <= 0.0 || cfg.init_power_max <= cfg.init_power_min) {
        throw std::invalid_argument("Initial distribution parameters are outside their valid ranges");
    }
    const std::set<std::string> initial_modes{"uniform", "normal", "zipf", "powerlaw", "hotspot", "exponential"};
    if (initial_modes.count(cfg.init_mode) == 0) {
        throw std::invalid_argument("Unknown initial weight distribution: " + cfg.init_mode);
    }
    return cfg;
}

std::vector<Probability> generate_initial_weights(const Config& cfg, std::size_t item_count, std::uint64_t seed_hint) {
    std::vector<Probability> weights(item_count, 1.0);
    const std::uint64_t seed = cfg.init_weight_seed != 0
                                   ? cfg.init_weight_seed
                                   : seed_hint;
    std::mt19937_64 rng(seed);
    const std::string mode = cfg.init_mode;
    if (mode == "uniform") {
        std::fill(weights.begin(), weights.end(), 1.0);
    } else if (mode == "normal") {
        std::normal_distribution<double> dist(cfg.init_mean, cfg.init_std);
        for (double& w : weights) w = std::max(dist(rng), 1e-6);
    } else if (mode == "exponential") {
        std::exponential_distribution<double> distribution(1.0 / cfg.init_exponential_mean);
        for (double& weight : weights) {
            const double drawn = distribution(rng);
            if (!std::isfinite(drawn)) {
                throw std::invalid_argument("Non-finite exponential weight; choose a smaller exponential mean");
            }
            weight = std::max(drawn, 1e-12);
        }
    } else if (mode == "zipf") {
        const double s = cfg.init_zipf_s > 0.0 ? cfg.init_zipf_s : 1.0;
        for (std::size_t i = 0; i < item_count; ++i) {
            weights[i] = 1.0 / std::pow(static_cast<double>(i + 1), s);
        }
    } else if (mode == "powerlaw") {
        const double alpha = cfg.init_power_alpha > 1e-9 ? cfg.init_power_alpha : 2.0;
        const double xmin = std::max(cfg.init_power_min, 1e-12);
        const double xmax = std::max(cfg.init_power_max, xmin);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        if (std::isfinite(xmax) && xmax > xmin) {
            const double a1 = std::pow(xmin, 1.0 - alpha);
            const double a2 = std::pow(xmax, 1.0 - alpha);
            for (double& w : weights) {
                const double r = u(rng);
                const double val = std::pow(a1 + (a2 - a1) * r, 1.0 / (1.0 - alpha));
                w = std::max(val, 1e-12);
            }
        } else {
            for (double& w : weights) {
                const double r = u(rng);
                const double val = xmin * std::pow(1.0 - r, -1.0 / (alpha - 1.0));
                w = std::max(val, 1e-12);
            }
        }
    } else if (mode == "hotspot") {
        const std::size_t hot_count = cfg.init_hot_fraction > 0.0
                                          ? std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(cfg.init_hot_fraction * item_count)))
                                          : 0;
        std::uniform_real_distribution<double> jitter(1.0 - cfg.init_jitter, 1.0 + cfg.init_jitter);
        for (std::size_t i = 0; i < item_count; ++i) {
            const bool is_hot = i < hot_count;
            const double base = is_hot ? cfg.init_hot_base : cfg.init_cold_base;
            weights[i] = std::max(base * jitter(rng), 1e-12);
        }
    }
    if (cfg.init_normalize && !weights.empty()) {
        const double maximum = *std::max_element(weights.begin(), weights.end());
        if (maximum > 0.0) {
            for (double& weight : weights) weight /= maximum;
        }
    }
    return weights;
}

struct SamplerResult {
    std::string name;
    std::size_t run_index{0};
    std::uint64_t init_seed{0};
    std::uint64_t sim_seed{0};
    DaDiagnostics diagnostics;
    double sample_time{0.0};
    double update_time{0.0};
    double cpu_sample_time{0.0};
    double cpu_update_time{0.0};
    std::uint64_t attempts{0};
    std::uint64_t accepted{0};
    std::uint64_t rejects{0};
    std::size_t rebuilds{0};
    double da_utilization{0.0};
    double da_expected_attempts{0.0};
    std::uint64_t da_updates{0};
    std::uint64_t da_bin_adjustments{0};
    double da_adjustments_per_update{0.0};
};

// SFINAE helper to read rebuild_count() if available.
template <typename Sampler>
auto rebuilds_of(const Sampler& sampler, int) -> decltype(sampler.rebuild_count(), std::size_t{}) {
    return static_cast<std::size_t>(sampler.rebuild_count());
}
template <typename Sampler>
std::size_t rebuilds_of(const Sampler&, ...) {
    return 0;
}

template <typename Sampler>
auto counters_of(Sampler& sampler,
                 std::uint64_t fallback_attempts,
                 std::uint64_t fallback_successes,
                 int) -> decltype(sampler.consume_counters(), SampleCounters{}) {
    SampleCounters counters = sampler.consume_counters();
    if (counters.attempts == 0 && fallback_attempts > 0) {
        counters.attempts = fallback_attempts;
    }
    if (counters.successes == 0 && fallback_successes > 0) {
        counters.successes = fallback_successes;
    }
    if (counters.rejects == 0 && counters.attempts >= counters.successes) {
        counters.rejects = counters.attempts - counters.successes;
    }
    return counters;
}

template <typename Sampler>
SampleCounters counters_of(Sampler&, std::uint64_t fallback_attempts, std::uint64_t fallback_successes, ...) {
    SampleCounters counters;
    counters.attempts = fallback_attempts;
    counters.successes = fallback_successes;
    counters.rejects = (fallback_attempts >= fallback_successes) ? fallback_attempts - fallback_successes : 0;
    return counters;
}

// Generate per-run weight updates and sampling.
template <typename Sampler>
SamplerResult run_once(const Config& cfg,
                       Sampler sampler,
                       std::uint64_t init_seed,
                       std::uint64_t update_seed) {
    SamplerResult out;
    out.name = typeid(Sampler).name(); // placeholder, caller should override
    Random::seed(static_cast<std::uint32_t>(init_seed ^ (init_seed >> 32)));

    // Initialize weights.
    std::vector<Probability> weights = generate_initial_weights(cfg, cfg.items, init_seed);
    if constexpr (std::is_same_v<Sampler, DynamicAliasSampler>) {
        if (cfg.da_diagnostics) {
            sampler.set_diagnostics(&out.diagnostics);
        }
    }
    sampler.build(weights);
    out.init_seed = init_seed;
    out.sim_seed = init_seed;

    // Update generator setup.
    std::mt19937_64 upd_rng(update_seed);
    std::uniform_real_distribution<double> delta_dist(-cfg.update_range, cfg.update_range);
    const bool use_zipf = (cfg.zipf_s > 0.0) && cfg.items > 0;
    std::vector<double> zipf_prefix;
    std::uniform_real_distribution<double> zipf_draw;
    if (use_zipf) {
        zipf_prefix.resize(cfg.items);
        double cumulative = 0.0;
        for (std::size_t i = 0; i < cfg.items; ++i) {
            cumulative += 1.0 / std::pow(static_cast<double>(i + 1), cfg.zipf_s);
            zipf_prefix[i] = cumulative;
        }
        zipf_draw = std::uniform_real_distribution<double>(0.0, zipf_prefix.back());
    }
    const std::size_t hot_count = cfg.hot_fraction > 0.0
                                      ? std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(cfg.hot_fraction * cfg.items)))
                                      : 0;
    std::uniform_int_distribution<std::size_t> global_index_dist(0, cfg.items > 0 ? cfg.items - 1 : 0);
    std::uniform_real_distribution<double> prob01(0.0, 1.0);

    auto pick_index = [&](std::mt19937_64& rng) -> std::size_t {
        if (cfg.items == 0) {
            return 0;
        }
        if (use_zipf) {
            double draw = zipf_draw(rng);
            auto it = std::lower_bound(zipf_prefix.begin(), zipf_prefix.end(), draw);
            if (it == zipf_prefix.end()) return zipf_prefix.size() - 1;
            return static_cast<std::size_t>(std::distance(zipf_prefix.begin(), it));
        }
        const bool choose_hot = (hot_count > 0) && (cfg.hot_probability > 0.0) && (prob01(rng) < cfg.hot_probability);
        if (choose_hot) {
            std::uniform_int_distribution<std::size_t> hot_dist(0, hot_count - 1);
            return hot_dist(rng);
        }
        return global_index_dist(rng);
    };

    auto quantize_delta = [&](double delta) -> double {
        if (cfg.quantize <= 0.0) return delta;
        double scaled = std::round(delta / cfg.quantize) * cfg.quantize;
        if (std::abs(scaled) < 1e-12) {
            scaled = (delta >= 0.0 ? 1.0 : -1.0) * cfg.quantize;
        }
        return std::clamp(scaled, -cfg.update_range, cfg.update_range);
    };

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto to_seconds = [](auto start, auto end) {
        return std::chrono::duration<double>(end - start).count();
    };

    // Run cycles: updates then draws.
    double accum_update = 0.0;
    double accum_sample = 0.0;
    double accum_cpu_update = 0.0;
    double accum_cpu_sample = 0.0;
    std::uint64_t attempts = 0;
    std::uint64_t accepted = 0;

    for (std::size_t cycle = 0; cycle < cfg.cycles; ++cycle) {
        // Updates
        const double cpu_update_start = thread_cpu_seconds();
        auto u_start = now();
        for (std::size_t u = 0; u < cfg.updates_per_cycle; ++u) {
            const std::size_t idx = pick_index(upd_rng);
            for (std::size_t b = 0; b < cfg.batch; ++b) {
                const double delta = quantize_delta(delta_dist(upd_rng));
                const double next = weights[idx] * (1.0 + delta);
                weights[idx] = next;
                sampler.update_weight(static_cast<EdgeId>(idx), next);
            }
        }
        auto u_end = now();
        const double cpu_update_end = thread_cpu_seconds();
        accum_update += to_seconds(u_start, u_end);
        accum_cpu_update += cpu_update_end - cpu_update_start;

        if constexpr (std::is_same_v<Sampler, DynamicAliasSampler>) {
            if (cfg.da_diagnostics) {
                sampler.observe_diagnostics();
            }
        }

        // Sampling
        const double cpu_sample_start = thread_cpu_seconds();
        auto s_start = now();
        for (std::size_t d = 0; d < cfg.draws; ++d) {
            EdgeId e = sampler.sample();
            ++attempts;
            if (e != kInvalidEdge) {
                ++accepted;
            }
        }
        auto s_end = now();
        const double cpu_sample_end = thread_cpu_seconds();
        accum_sample += to_seconds(s_start, s_end);
        accum_cpu_sample += cpu_sample_end - cpu_sample_start;
    }

    auto counters = counters_of(sampler, attempts, accepted, 0);
    out.sample_time = accum_sample;
    out.update_time = accum_update;
    out.cpu_sample_time = accum_cpu_sample;
    out.cpu_update_time = accum_cpu_update;
    out.attempts = counters.attempts;
    out.accepted = counters.successes;
    out.rejects = counters.rejects;
    out.rebuilds = rebuilds_of(sampler, 0);
    if constexpr (std::is_same_v<Sampler, DynamicAliasSampler>) {
        if (cfg.da_diagnostics) {
            out.da_utilization = out.diagnostics.mean_utilization();
            out.da_expected_attempts = out.diagnostics.mean_expected_attempts();
            out.da_updates = out.diagnostics.updates;
            out.da_bin_adjustments = out.diagnostics.bin_adjustments;
            out.da_adjustments_per_update = out.diagnostics.mean_adjustments();
        }
    }
    return out;
}

struct Summary {
    std::string name;
    std::vector<double> sample_times;
    std::vector<double> update_times;
    std::vector<double> cpu_sample_times;
    std::vector<double> cpu_update_times;
    std::vector<std::uint64_t> attempts;
    std::vector<std::uint64_t> accepted;
    std::vector<std::uint64_t> rejects;
    std::vector<std::size_t> rebuilds;
    std::vector<double> da_utilizations;
    std::vector<double> da_expected_attempts;
    std::vector<double> da_updates;
    std::vector<double> da_bin_adjustments;
    std::vector<double> da_adjustments_per_update;
};

struct TimingRecord {
    std::string sampler;
    std::size_t run;
    std::size_t worker;
    std::uint64_t seed;
    double sample_time;
    double update_time;
    double cpu_sample_time;
    double cpu_update_time;
    std::size_t method_position;
};

void write_timing_records(const std::string& path, std::vector<TimingRecord>& records) {
    std::sort(records.begin(), records.end(), [](const auto& left, const auto& right) {
        return left.run != right.run ? left.run < right.run : left.sampler < right.sampler;
    });
    std::ofstream stream(path + ".timing.csv");
    if (!stream) {
        throw std::runtime_error("failed to open per-run timing output");
    }
    stream << "sampler,run,worker,seed,total_time,sample_time,update_time,"
           << "cpu_total_time,cpu_sample_time,cpu_update_time,method_position\n" << std::setprecision(17);
    for (const auto& record : records) {
        stream << record.sampler << ',' << record.run << ',' << record.worker << ',' << record.seed
               << ',' << record.sample_time + record.update_time << ',' << record.sample_time << ',' << record.update_time
               << ',' << record.cpu_sample_time + record.cpu_update_time
               << ',' << record.cpu_sample_time << ',' << record.cpu_update_time
               << ',' << record.method_position << '\n';
    }
    if (!stream) {
        throw std::runtime_error("failed to write per-run timing output");
    }
}

double mean(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}
double stddev(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double m = mean(v);
    double acc = 0.0;
    for (double x : v) {
        double d = x - m;
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(v.size()));
}

void write_summary(const std::string& path, const std::vector<Summary>& summaries) {
    // Ensure parent directories exist (best-effort).
    auto make_dirs = [](const std::string& dir, const auto& self) -> void {
        if (dir.empty() || dir == "." || dir == "/") return;
        if (::mkdir(dir.c_str(), 0755) == 0) return;
        if (errno == EEXIST) return;
        if (errno == ENOENT) {
            std::size_t pos = dir.find_last_of("/\\");
            if (pos != std::string::npos) {
                self(dir.substr(0, pos), self);
                ::mkdir(dir.c_str(), 0755);
            }
        }
    };
    const std::size_t pos = path.find_last_of("/\\");
    if (pos != std::string::npos) {
        make_dirs(path.substr(0, pos), make_dirs);
    }
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("failed to open output: " + path);
    }
    out << "sampler,run_count,cpu_total_mean,cpu_total_std,cpu_sample_mean,cpu_sample_std,cpu_update_time_mean,cpu_update_time_std,"
        << "total_mean,total_std,sample_mean,sample_std,update_time_mean,update_time_std,attempts_mean,accepted_mean,rejects_mean,rebuilds_mean,"
        << "da_utilization_mean,da_utilization_std,da_expected_attempts_mean,da_updates_mean,da_bin_adjustments_mean,da_adjustments_per_update_mean\n";
    for (const auto& s : summaries) {
        const double sample_m = mean(s.sample_times);
        const double sample_sd = stddev(s.sample_times);
        const double update_m = mean(s.update_times);
        const double update_sd = stddev(s.update_times);
        std::vector<double> totals;
        totals.reserve(s.sample_times.size());
        for (std::size_t i = 0; i < s.sample_times.size(); ++i) {
            totals.push_back(s.sample_times[i] + s.update_times[i]);
        }
        const double total_m = mean(totals);
        const double total_sd = stddev(totals);
        std::vector<double> cpu_totals;
        cpu_totals.reserve(s.cpu_sample_times.size());
        for (std::size_t run = 0; run < s.cpu_sample_times.size(); ++run) {
            cpu_totals.push_back(s.cpu_sample_times[run] + s.cpu_update_times[run]);
        }
        const auto cpu_total_stats = worker_cpu::statistics(cpu_totals);
        const auto cpu_sample_stats = worker_cpu::statistics(s.cpu_sample_times);
        const auto cpu_update_stats = worker_cpu::statistics(s.cpu_update_times);
        const std::uint64_t attempts_sum = s.attempts.empty() ? 0 : std::accumulate(s.attempts.begin(), s.attempts.end(), std::uint64_t{0});
        const std::uint64_t accepted_sum = s.accepted.empty() ? 0 : std::accumulate(s.accepted.begin(), s.accepted.end(), std::uint64_t{0});
        const std::uint64_t rejects_sum = s.rejects.empty() ? 0 : std::accumulate(s.rejects.begin(), s.rejects.end(), std::uint64_t{0});
        const double attempts_m = s.attempts.empty() ? 0.0
                                                    : static_cast<double>(attempts_sum) / static_cast<double>(s.attempts.size());
        const double accepted_m = s.accepted.empty() ? 0.0
                                                    : static_cast<double>(accepted_sum) / static_cast<double>(s.accepted.size());
        const double rejects_m = s.rejects.empty() ? 0.0
                                                  : static_cast<double>(rejects_sum) / static_cast<double>(s.rejects.size());
        const double rebuild_m = s.rebuilds.empty()
                                     ? 0.0
                                     : static_cast<double>(std::accumulate(s.rebuilds.begin(), s.rebuilds.end(), std::size_t{0})) /
                                           static_cast<double>(s.rebuilds.size());

        out << s.name << ',' << s.sample_times.size() << ','
            << std::fixed << std::setprecision(6)
            << cpu_total_stats.mean << ',' << cpu_total_stats.stddev << ','
            << cpu_sample_stats.mean << ',' << cpu_sample_stats.stddev << ','
            << cpu_update_stats.mean << ',' << cpu_update_stats.stddev << ','
            << total_m << ',' << total_sd << ','
            << sample_m << ',' << sample_sd << ','
            << update_m << ',' << update_sd << ','
            << std::setprecision(0) << attempts_m << ',' << accepted_m << ',' << rejects_m << ','
            << std::defaultfloat << rebuild_m;
        if (s.da_utilizations.empty()) {
            out << ",nan,nan,nan,nan,nan,nan";
        } else {
            const double utilization_mean = mean(s.da_utilizations);
            const double utilization_std = std::isfinite(utilization_mean)
                                               ? stddev(s.da_utilizations)
                                               : std::numeric_limits<double>::quiet_NaN();
            out << std::setprecision(12)
                << ',' << utilization_mean << ',' << utilization_std
                << ',' << mean(s.da_expected_attempts) << ',' << mean(s.da_updates)
                << ',' << mean(s.da_bin_adjustments) << ',' << mean(s.da_adjustments_per_update);
        }
        out << '\n';
    }
}

void write_configuration(const Config& cfg, const std::vector<std::uint64_t>& run_seeds) {
    std::ofstream out(cfg.output_path + ".metadata.json");
    if (!out) {
        throw std::runtime_error("failed to write experiment configuration metadata");
    }
    out << std::setprecision(17)
        << "{\n  \"schema\": \"da_icde27_v1\",\n"
        << "  \"da_mass_precision\": \"" << da_precision::name << "\",\n"
        << "  \"da_mass_digits\": " << std::numeric_limits<da_precision::Mass>::digits << ",\n"
        << "  \"da_mass_bytes\": " << sizeof(da_precision::Mass) << ",\n"
        << "  \"timing_schema\": \"worker_thread_cpu_v1\",\n"
        << "  \"method_execution\": \"sequential_method_groups_v1\",\n"
        << "  \"elapsed_clock\": \"std::chrono::steady_clock\",\n"
        << "  \"cpu_clock\": \"CLOCK_THREAD_CPUTIME_ID\",\n"
        << "  \"cpu_time_scope\": \"current worker thread user and system CPU time\",\n"
        << "  \"timing_unit\": \"seconds\",\n"
        << "  \"timing_nesting\": \"cpu_start, elapsed_start, workload, elapsed_end, cpu_end\",\n"
        << "  \"da_diagnostics_enabled\": " << (cfg.da_diagnostics ? "true" : "false") << ",\n"
        << "  \"update_rule\": \"multiplicative\",\n"
        << "  \"initial_normalization\": \"" << (cfg.init_normalize ? "maximum" : "none") << "\",\n"
        << "  \"normal_clamp_before_normalization\": 1e-6,\n"
        << "  \"exponential_clamp_before_normalization\": 1e-12,\n"
        << "  \"da_utilization_observation\": \"after updates, before draws, once per cycle\",\n"
        << "  \"da_utilization_aggregation\": \"arithmetic cycle mean per run, then arithmetic run mean\",\n"
        << "  \"da_expected_attempts_aggregation\": \"mean of reciprocal positive utilizations at the same observations\",\n"
        << "  \"da_bin_adjustments\": \"positive mass transfers per run, including numeric corrections\",\n"
        << "  \"da_updates\": \"all update calls, including unchanged weights\",\n"
        << "  \"items\": " << cfg.items << ",\n"
        << "  \"cycles\": " << cfg.cycles << ",\n"
        << "  \"draws\": " << cfg.draws << ",\n"
        << "  \"updates_per_cycle\": " << cfg.updates_per_cycle << ",\n"
        << "  \"batch\": " << cfg.batch << ",\n"
        << "  \"gamma\": " << cfg.update_range << ",\n"
        << "  \"quantize\": " << cfg.quantize << ",\n"
        << "  \"update_hot_fraction\": " << cfg.hot_fraction << ",\n"
        << "  \"update_hot_probability\": " << cfg.hot_probability << ",\n"
        << "  \"update_zipf_exponent\": " << cfg.zipf_s << ",\n"
        << "  \"initial_distribution\": " << std::quoted(cfg.init_mode) << ",\n"
        << "  \"initial_normal_mean\": " << cfg.init_mean << ",\n"
        << "  \"initial_normal_std\": " << cfg.init_std << ",\n"
        << "  \"initial_exponential_mean\": " << cfg.init_exponential_mean << ",\n"
        << "  \"initial_exponential_rate\": " << 1.0 / cfg.init_exponential_mean << ",\n"
        << "  \"initial_zipf_exponent\": " << cfg.init_zipf_s << ",\n"
        << "  \"initial_hot_fraction\": " << cfg.init_hot_fraction << ",\n"
        << "  \"initial_hot_base\": " << cfg.init_hot_base << ",\n"
        << "  \"initial_cold_base\": " << cfg.init_cold_base << ",\n"
        << "  \"initial_jitter\": " << cfg.init_jitter << ",\n"
        << "  \"initial_power_alpha\": " << cfg.init_power_alpha << ",\n"
        << "  \"initial_power_min\": " << cfg.init_power_min << ",\n"
        << "  \"initial_power_max\": " << cfg.init_power_max << ",\n"
        << "  \"initial_weight_seed_override\": " << cfg.init_weight_seed << ",\n"
        << "  \"samplers\": " << std::quoted(cfg.sampler_list.empty() ? "all" : cfg.sampler_list) << ",\n"
        << "  \"runs\": " << cfg.runs << ",\n"
        << "  \"workers\": " << cfg.workers << ",\n"
        << "  \"run_seeds\": [";
    for (std::size_t run = 0; run < run_seeds.size(); ++run) {
        out << (run == 0 ? "" : ", ") << run_seeds[run];
    }
    out << "]\n}\n";
}

// Parse sampler list ("pa,alias") into enum set.
std::vector<std::string> split_samplers(const std::string& list) {
    if (list.empty()) return {};
    std::vector<std::string> out;
    std::string cur;
    for (char c : list) {
        if (c == ',') {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--build-info") {
        da_precision::write_build_info(std::cout);
        return 0;
    }
    Config cfg = parse_args(argc, argv);
    std::vector<std::string> sampler_tokens = split_samplers(cfg.sampler_list);
    if (sampler_tokens.empty()) {
        sampler_tokens = {"rejection", "fenwick", "alias", "pa", "pa_star", "bus", "ft", "ft_exact"};
    }
    const std::set<std::string> supported{"rejection", "fenwick", "alias", "pa", "pa_star", "bus", "ft", "ft_exact"};
    std::set<std::string> seen;
    for (auto& sampler : sampler_tokens) {
        if (sampler == "pa*" || sampler == "pa-star") sampler = "pa_star";
        if (sampler == "ft-exact") sampler = "ft_exact";
        if (supported.count(sampler) == 0) {
            throw std::invalid_argument("Unknown sampler: " + sampler);
        }
        if (!seen.insert(sampler).second) {
            throw std::invalid_argument("Duplicate sampler: " + sampler);
        }
    }
    cfg.sampler_list.clear();
    for (const auto& sampler : sampler_tokens) {
        if (!cfg.sampler_list.empty()) cfg.sampler_list += ',';
        cfg.sampler_list += sampler;
    }
    const std::uint64_t seed_base = cfg.init_seed != 0
                                        ? cfg.init_seed
                                        : static_cast<std::uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::vector<std::uint64_t> run_seeds(cfg.runs);
    for (std::size_t run = 0; run < cfg.runs; ++run) {
        run_seeds[run] = seed_base + run;
    }

    // Prepare per-sampler accumulators.
    std::vector<Summary> summaries;
    std::vector<SamplerResult> diagnostics_records;
    std::vector<TimingRecord> timing_records;
    auto ensure_summary = [&](const std::string& name) -> Summary& {
        for (auto& s : summaries) {
            if (s.name == name) return s;
        }
        summaries.push_back(Summary{name});
        return summaries.back();
    };

    std::mutex summary_mutex;
    std::vector<std::thread> threads;
    std::atomic<std::size_t> counter{0};
    std::exception_ptr worker_error;
    std::size_t method_position = 0;

    auto record_cpu_timing = [&](Summary& summary, const SamplerResult& result,
                                 std::size_t run_index, std::size_t worker_id) {
        summary.cpu_sample_times.push_back(result.cpu_sample_time);
        summary.cpu_update_times.push_back(result.cpu_update_time);
        timing_records.push_back(TimingRecord{result.name, run_index + 1, worker_id + 1, result.init_seed,
                                               result.sample_time, result.update_time,
                                               result.cpu_sample_time, result.cpu_update_time, method_position});
    };

    auto worker = [&](std::size_t worker_id, const std::string& method) {
        try {
            while (true) {
                const std::size_t run_idx = counter.fetch_add(1);
                if (run_idx >= cfg.runs) break;
                const std::uint64_t base_seed = run_seeds[run_idx];
                const std::uint64_t update_seed = base_seed ^ 0x9e3779b97f4a7c15ull;
                const auto execute_sampler = [&](auto sampler, const std::string& label) {
                    auto result = run_once(cfg, std::move(sampler), base_seed, update_seed);
                    result.name = label;
                    std::lock_guard<std::mutex> lock(summary_mutex);
                    auto& summary = ensure_summary(label);
                    record_cpu_timing(summary, result, run_idx, worker_id);
                    summary.sample_times.push_back(result.sample_time);
                    summary.update_times.push_back(result.update_time);
                    summary.attempts.push_back(result.attempts);
                    summary.accepted.push_back(result.accepted);
                    summary.rejects.push_back(result.rejects);
                    summary.rebuilds.push_back(result.rebuilds);
                    if (label == "Alias" && cfg.da_diagnostics) {
                        summary.da_utilizations.push_back(result.da_utilization);
                        summary.da_expected_attempts.push_back(result.da_expected_attempts);
                        summary.da_updates.push_back(static_cast<double>(result.da_updates));
                        summary.da_bin_adjustments.push_back(static_cast<double>(result.da_bin_adjustments));
                        summary.da_adjustments_per_update.push_back(result.da_adjustments_per_update);
                        result.run_index = run_idx + 1;
                        diagnostics_records.push_back(result);
                    }
                };
                if (method == "rejection") execute_sampler(RejectionSampler{}, "Rejection");
                else if (method == "fenwick") execute_sampler(FenwickSampler{}, "Fenwick");
                else if (method == "alias") execute_sampler(DynamicAliasSampler{}, "Alias");
                else if (method == "pa") execute_sampler(proposal_array::ProposalArraySampler{}, "PA");
                else if (method == "pa_star") execute_sampler(proposal_array::ProposalArrayStarSampler{}, "PA*");
                else if (method == "bus") execute_sampler(bus_zhang::BucketSampler{}, "BUS");
                else if (method == "ft") execute_sampler(ft_matias::FTSampler{}, "FT");
                else if (method == "ft_exact") execute_sampler(ft_matias::FTExactSampler{}, "FTExact");
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(summary_mutex);
            if (!worker_error) worker_error = std::current_exception();
            counter.store(cfg.runs);
        }
    };

    for (const std::string& method : sampler_tokens) {
        ++method_position;
        counter.store(0);
        threads.clear();
        for (std::size_t worker_id = 0; worker_id < std::min(cfg.workers, cfg.runs); ++worker_id) {
            threads.emplace_back(worker, worker_id, std::cref(method));
        }
        for (auto& thread : threads) thread.join();
        if (worker_error) std::rethrow_exception(worker_error);
    }

    write_summary(cfg.output_path, summaries);
    write_timing_records(cfg.output_path, timing_records);
    write_configuration(cfg, run_seeds);
    if (cfg.da_diagnostics) {
        std::ofstream diagnostics_csv(cfg.output_path + ".da_diagnostics.csv");
        if (!diagnostics_csv) {
            throw std::runtime_error("failed to open DA diagnostics CSV");
        }
        write_da_diagnostics_header(diagnostics_csv);
        std::sort(diagnostics_records.begin(), diagnostics_records.end(), [](const auto& left, const auto& right) {
            return left.run_index < right.run_index;
        });
        for (const auto& record : diagnostics_records) {
            write_da_diagnostics_row(diagnostics_csv, record.run_index, record.init_seed, record.sim_seed,
                                     record.diagnostics, record.sample_time, record.update_time);
        }
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
