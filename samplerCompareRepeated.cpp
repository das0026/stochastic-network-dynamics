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

#include "samplers/random.hpp"
#include "samplers/samplingBaseline.hpp"
#include "samplers/samplingDynamicAlias.hpp"
#include "samplers/samplingExistingMethods.hpp"

namespace {

struct Config {
    std::size_t draws{200};
    std::size_t cycles{10};
    std::size_t updates_per_cycle{10};
    std::size_t items{10000};
    double update_range{0.01};
    double quantize{0.0};
    double hot_fraction{0.0};
    double hot_probability{0.0};
    double zipf_s{0.0};
    std::size_t batch{1};
    std::uint64_t init_seed{0}; // 0 => use timestamp per run
    std::string init_mode{"uniform"};
    double init_mean{1.0};
    double init_std{0.25};
    double init_zipf_s{1.0};
    double init_hot_fraction{0.1};
    double init_hot_base{5.0};
    double init_cold_base{1.0};
    double init_jitter{0.1};
    bool init_normalize{true};
    std::uint64_t init_weight_seed{0};
    double init_power_alpha{2.0};
    double init_power_min{1e-3};
    double init_power_max{1e3};
    std::size_t alias_max_retries{0};
    std::size_t runs{1};
    std::size_t workers{1};
    std::string sampler_list; // comma-separated; empty => all
    std::string output_path{"result/sampling/sampler_compare_summary.csv"};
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
    cfg.draws = parse_size_flag(argc, argv, "--draws", cfg.draws);
    cfg.cycles = parse_size_flag(argc, argv, "--cycles", cfg.cycles);
    cfg.updates_per_cycle = parse_size_flag(argc, argv, "--updates-per-cycle", cfg.updates_per_cycle);
    cfg.items = parse_size_flag(argc, argv, "--items", cfg.items);
    cfg.update_range = std::max(0.0, parse_double_flag(argc, argv, "--update-range", cfg.update_range));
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
    cfg.init_cold_base = parse_double_flag(argc, argv, "--init-cold-base", cfg.init_cold_base);
    cfg.init_jitter = clamp(parse_double_flag(argc, argv, "--init-jitter", cfg.init_jitter), 0.0, 1.0);
    cfg.init_normalize = parse_bool_flag(argc, argv, "--init-normalize", cfg.init_normalize ? 1 : 0);
    cfg.init_weight_seed = parse_uint64_flag(argc, argv, "--init-weight-seed", cfg.init_weight_seed);
    cfg.init_power_alpha = parse_double_flag(argc, argv, "--init-power-alpha", cfg.init_power_alpha);
    cfg.init_power_min = parse_double_flag(argc, argv, "--init-power-min", cfg.init_power_min);
    cfg.init_power_max = parse_double_flag(argc, argv, "--init-power-max", cfg.init_power_max);
    cfg.alias_max_retries = parse_size_flag(argc, argv, "--alias-max-retries", cfg.alias_max_retries);
    cfg.runs = std::max<std::size_t>(1, parse_size_flag(argc, argv, "--runs", cfg.runs));
    cfg.workers = std::max<std::size_t>(1, parse_size_flag(argc, argv, "--workers", cfg.workers));
    cfg.output_path = parse_string_flag(argc, argv, "--output", cfg.output_path);
    cfg.sampler_list = parse_string_flag(argc, argv, "--samplers", cfg.sampler_list);
    return cfg;
}

std::vector<Probability> generate_initial_weights(const Config& cfg, std::size_t item_count, std::uint64_t seed_hint) {
    std::vector<Probability> weights(item_count, 1.0);
    const std::uint64_t seed = cfg.init_weight_seed != 0
                                   ? cfg.init_weight_seed
                                   : (cfg.init_seed != 0 ? cfg.init_seed : seed_hint);
    std::mt19937_64 rng(seed);
    const std::string mode = cfg.init_mode;
    if (mode == "uniform") {
        std::fill(weights.begin(), weights.end(), 1.0);
    } else if (mode == "normal") {
        std::normal_distribution<double> dist(cfg.init_mean, cfg.init_std);
        for (double& w : weights) w = std::max(dist(rng), 1e-12);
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
        const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
        if (sum > 0.0) {
            const double target_sum = cfg.init_mean * static_cast<double>(weights.size());
            const double scale = target_sum / sum;
            for (double& w : weights) w *= scale;
        }
    }
    return weights;
}

struct SamplerResult {
    std::string name;
    double sample_time{0.0};
    double update_time{0.0};
    std::uint64_t attempts{0};
    std::uint64_t accepted{0};
    std::uint64_t rejects{0};
    std::size_t rebuilds{0};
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

    // Initialize weights.
    std::vector<Probability> weights = generate_initial_weights(cfg, cfg.items, init_seed);
    sampler.build(weights);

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
        return scaled;
    };

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto to_seconds = [](auto start, auto end) {
        return std::chrono::duration<double>(end - start).count();
    };

    // Run cycles: updates then draws.
    double accum_update = 0.0;
    double accum_sample = 0.0;
    std::uint64_t attempts = 0;
    std::uint64_t accepted = 0;

    for (std::size_t cycle = 0; cycle < cfg.cycles; ++cycle) {
        // Updates
        auto u_start = now();
        for (std::size_t u = 0; u < cfg.updates_per_cycle; ++u) {
            const std::size_t idx = pick_index(upd_rng);
            for (std::size_t b = 0; b < cfg.batch; ++b) {
                const double delta = quantize_delta(delta_dist(upd_rng));
                const double next = std::max(0.0, weights[idx] + delta);
                weights[idx] = next;
                sampler.update_weight(static_cast<EdgeId>(idx), next);
            }
        }
        auto u_end = now();
        accum_update += to_seconds(u_start, u_end);

        // Sampling
        auto s_start = now();
        for (std::size_t d = 0; d < cfg.draws; ++d) {
            EdgeId e = sampler.sample();
            ++attempts;
            if (e != kInvalidEdge) {
                ++accepted;
            }
        }
        auto s_end = now();
        accum_sample += to_seconds(s_start, s_end);
    }

    auto counters = counters_of(sampler, attempts, accepted, 0);
    out.sample_time = accum_sample;
    out.update_time = accum_update;
    out.attempts = counters.attempts;
    out.accepted = counters.successes;
    out.rejects = counters.rejects;
    out.rebuilds = rebuilds_of(sampler, 0);
    return out;
}

struct Summary {
    std::string name;
    std::vector<double> sample_times;
    std::vector<double> update_times;
    std::vector<std::uint64_t> attempts;
    std::vector<std::uint64_t> accepted;
    std::vector<std::uint64_t> rejects;
    std::vector<std::size_t> rebuilds;
};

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
    out << "sampler,run_count,total_mean,total_std,sample_mean,sample_std,update_time_mean,update_time_std,attempts_mean,accepted_mean,rejects_mean,rebuilds_mean\n";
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
            << total_m << ',' << total_sd << ','
            << sample_m << ',' << sample_sd << ','
            << update_m << ',' << update_sd << ','
            << std::setprecision(0) << attempts_m << ',' << accepted_m << ',' << rejects_m << ','
            << std::defaultfloat << rebuild_m << '\n';
    }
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

bool want_sampler(const std::set<std::string>& wanted, const std::string& name) {
    if (wanted.empty()) return true;
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return wanted.count(lower) > 0;
}

} // namespace

int main(int argc, char** argv) {
    Config cfg = parse_args(argc, argv);
    const std::vector<std::string> sampler_tokens = split_samplers(cfg.sampler_list);
    const std::set<std::string> wanted(sampler_tokens.begin(), sampler_tokens.end());

    // Prepare per-sampler accumulators.
    std::vector<Summary> summaries;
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

    auto worker = [&](std::size_t worker_id) {
        while (true) {
            const std::size_t run_idx = counter.fetch_add(1);
            if (run_idx >= cfg.runs) break;

            // Derive seeds per run.
            const std::uint64_t base_seed = (cfg.init_seed != 0)
                                                ? cfg.init_seed + run_idx
                                                : static_cast<std::uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()) + run_idx;
            const std::uint64_t update_seed = base_seed ^ 0x9e3779b97f4a7c15ull;

            // Run each sampler (respect selection).
            if (want_sampler(wanted, "rejection")) {
                auto r = run_once(cfg, RejectionSampler{}, base_seed, update_seed);
                r.name = "Rejection";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
            if (want_sampler(wanted, "fenwick")) {
                auto r = run_once(cfg, FenwickSampler{}, base_seed, update_seed);
                r.name = "Fenwick";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
            if (want_sampler(wanted, "alias")) {
                DynamicAliasSampler sampler;
                sampler.set_rng(RngAdapter{&Random::uniform_index, &Random::uniform_close_open});
                sampler.set_max_retries(cfg.alias_max_retries);
                auto r = run_once(cfg, sampler, base_seed, update_seed);
                r.name = "Alias";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
            if (want_sampler(wanted, "pa")) {
                auto r = run_once(cfg, proposal_array::ProposalArraySampler{}, base_seed, update_seed);
                r.name = "PA";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
            if (want_sampler(wanted, "pa_star") || want_sampler(wanted, "pa*") || want_sampler(wanted, "pa-star")) {
                auto r = run_once(cfg, proposal_array::ProposalArrayStarSampler{}, base_seed, update_seed);
                r.name = "PA*";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
            if (want_sampler(wanted, "bus")) {
                auto r = run_once(cfg, bus_zhang::BucketSampler{}, base_seed, update_seed);
                r.name = "BUS";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
            if (want_sampler(wanted, "ft")) {
                auto r = run_once(cfg, ft_matias::FTSampler{}, base_seed, update_seed);
                r.name = "FT";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
            if (want_sampler(wanted, "ft_exact") || want_sampler(wanted, "ft-exact")) {
                auto r = run_once(cfg, ft_matias::FTExactSampler{}, base_seed, update_seed);
                r.name = "FTExact";
                std::lock_guard<std::mutex> lock(summary_mutex);
                auto& s = ensure_summary(r.name);
                s.sample_times.push_back(r.sample_time);
                s.update_times.push_back(r.update_time);
                s.attempts.push_back(r.attempts);
                s.accepted.push_back(r.accepted);
                s.rejects.push_back(r.rejects);
                s.rebuilds.push_back(r.rebuilds);
            }
        }
    };

    // Spawn workers.
    for (std::size_t w = 0; w < cfg.workers; ++w) {
        threads.emplace_back(worker, w);
    }
    for (auto& t : threads) {
        t.join();
    }

    write_summary(cfg.output_path, summaries);
    return 0;
}
