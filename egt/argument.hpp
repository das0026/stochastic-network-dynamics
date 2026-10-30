#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "commonStructure.h"
#include "samplers/daDiagnostics.hpp"
#include "samplers/workerCpuTime.hpp"

struct ProfileOptions {
    bool enabled{false};
    std::string profiler_path;
};

struct ConfigMetadata {
    bool loaded_from_file{false};
    std::string source_path;
};

inline std::string trim_copy(const std::string& input) {
    std::size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start]))) {
        ++start;
    }
    std::size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
        --end;
    }
    return input.substr(start, end - start);
}

inline std::vector<double> parse_ratio_weights(const std::string& spec) {
    std::string normalized = spec;
    std::replace(normalized.begin(), normalized.end(), ';', ',');
    std::vector<double> weights;
    std::stringstream ss(normalized);
    std::string token;
    while (std::getline(ss, token, ',')) {
        const std::string trimmed = trim_copy(token);
        if (trimmed.empty()) {
            continue;
        }
        const double value = std::stod(trimmed);
        if (!std::isfinite(value) || value < 0.0) {
            throw std::runtime_error("ratio weights must be non-negative finite values");
        }
        weights.push_back(value);
    }
    if (weights.empty()) {
        throw std::runtime_error("ratio: requires at least one weight");
    }
    return weights;
}

// Minimal runtime configuration, will be extended as the CLI matures.
struct SimulationConfig {
    std::string graph_path;
    std::string payoff_path;
    std::string payoff_matrix_inline;
    std::string strategy_path;
    std::string output_path;
    std::uint64_t max_steps{0};
    double beta{1.0};
    BetaMode beta_mode{BetaMode::Fixed};
    bool beta_auto_computed{false};
    bool continuous_time{false};
    std::uint32_t rng_seed{42u};
    EdgeSelectionMode selection_mode{EdgeSelectionMode::NodeUniform};
    SamplerBackend sampler_backend{SamplerBackend::Fenwick};
    bool enable_weak_stop{false};
    double weak_rate_threshold{0.0};
    GraphGenerator graph_type{GraphGenerator::Custom};
    std::size_t grid_width{0};
    std::size_t grid_height{0};
    std::size_t er_nodes{0};
    double er_probability{0.0};
    std::size_t ba_nodes{0};
    std::size_t ba_m{0};
    std::uint64_t graph_seed{42u};
    bool invert_graph{false};
    InitialStrategyMode initial_strategy_mode{InitialStrategyMode::Random};
    std::size_t strategy_count{2};
    bool strategy_count_overridden{false};
    std::vector<double> initial_strategy_weights;
    double mutation_rate{0.0};
    double weight_perturb_prob{0.0};
    double weight_perturb_scale{0.0};
    ProfileOptions profile;
    bool da_diagnostics{false};
    bool cpu_timing{false};
    bool egt_event_timing{false};
    bool egt_sampler_counters{false};
    std::string egt_rng_mode{"independent"};
    std::uint64_t egt_stream_seed{42u};
    ConfigMetadata metadata;
    std::string event_log_path;
    bool enable_asserts{false};
    UpdateMode update_mode{UpdateMode::AsyncSingle};
    std::size_t k_sync_events{1};
    std::string command_log_path;
    std::string stop_log_path;
    std::size_t event_log_stride{1};
    int rejection_max_attempts{1'000'000};
    UtilityAggregation utility_aggregation{UtilityAggregation::Average};
    UtilityTransform utility_transform{UtilityTransform::None};
    SigmaRuleType sigma_rule{SigmaRuleType::Fermi};
    std::size_t stable_window{0};
    double stable_delta{0.01};
    std::size_t zero_rate_grace{1};
    double voter_update_prob{1.0};
    std::string voter_weight_mode{"probability"};
    std::string voter_sample_timing{"batch"};
    std::string voter_workload_mode{"simulation"};
    std::string voter_execution_mode{"staged"};
    bool voter_sampler_counters{false};
    std::size_t voter_steps{0};
    EdgeProbMode edge_prob_mode{EdgeProbMode::Uniform};
    double edge_prob_beta{1.0};
    double power_alpha{3.0};
    std::string dynamic_mode{"none"};
    double dynamic_prob{0.0};
    std::size_t dynamic_batch_size{1};
    double dynamic_weight_range{0.2}; // jitter range r in [-r, r], factor = 1 + jitter
};

#include <cstdlib>
#include <fstream>
#include <sstream>

void parse_config_yaml(const std::string& text, SimulationConfig& config);
void parse_config_json(const std::string& text, SimulationConfig& config);

inline SimulationConfig parse_arguments(int argc, char** argv) {
    SimulationConfig config{};
    auto load_config_file = [&](const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("failed to open config file: " + path);
        }
        std::stringstream buffer;
        buffer << in.rdbuf();
        const std::string text = buffer.str();

        if (text.find('{') != std::string::npos) {
            parse_config_json(text, config);
        } else {
            parse_config_yaml(text, config);
        }
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + name);
            }
            ++i;
            return argv[i];
        };

        if (arg == "--config") {
            const std::string path = require_value("--config");
            load_config_file(path);
            config.metadata.loaded_from_file = true;
            config.metadata.source_path = path;
        } else if (arg == "--graph") {
            config.graph_path = require_value("--graph");
        } else if (arg == "--payoff") {
            config.payoff_path = require_value("--payoff");
        } else if (arg == "--payoff-matrix") {
            config.payoff_matrix_inline = require_value("--payoff-matrix");
        } else if (arg == "--strategy") {
            config.strategy_path = require_value("--strategy");
        } else if (arg == "--output") {
            config.output_path = require_value("--output");
        } else if (arg == "--max-steps") {
            config.max_steps = static_cast<std::uint64_t>(std::stoull(require_value("--max-steps")));
        } else if (arg == "--steps") {
            config.voter_steps = static_cast<std::size_t>(std::stoull(require_value("--steps")));
        } else if (arg == "--beta") {
            config.beta = std::stod(require_value("--beta"));
        } else if (arg == "--beta-mode") {
            const std::string mode = require_value("--beta-mode");
            if (mode == "auto" || mode == "Auto") {
                config.beta_mode = BetaMode::Auto;
            } else if (mode == "fixed" || mode == "Fixed") {
                config.beta_mode = BetaMode::Fixed;
            } else {
                throw std::runtime_error("unknown beta mode: " + mode);
            }
        } else if (arg == "--rng-seed") {
            config.rng_seed = static_cast<std::uint32_t>(std::stoul(require_value("--rng-seed")));
            config.egt_stream_seed = config.rng_seed;
        } else if (arg == "--selection-mode") {
            const std::string mode = require_value("--selection-mode");
            if (mode == "node") {
                config.selection_mode = EdgeSelectionMode::NodeUniform;
            } else if (mode == "edge") {
                config.selection_mode = EdgeSelectionMode::EdgeUniform;
            } else if (mode == "weighted") {
                config.selection_mode = EdgeSelectionMode::EdgeWeighted;
            } else {
                throw std::runtime_error("unknown selection mode: " + mode);
            }
        } else if (arg == "--samplers") {
            const std::string backend = require_value("--samplers");
            const auto comma = backend.find(',');
            std::string token = comma == std::string::npos ? backend : backend.substr(0, comma);
            token = trim_copy(token);
            std::transform(token.begin(), token.end(), token.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (token == "rejection") {
                config.sampler_backend = SamplerBackend::Rejection;
            } else if (token == "rejection-naive" || token == "rejectionnaive" || token == "rej-naive") {
                config.sampler_backend = SamplerBackend::RejectionNaive;
            } else if (token == "fenwick") {
                config.sampler_backend = SamplerBackend::Fenwick;
            } else if (token == "alias") {
                config.sampler_backend = SamplerBackend::DynamicAlias;
            } else if (token == "pa") {
                config.sampler_backend = SamplerBackend::ProposalArray;
            } else if (token == "pa*" || token == "pa_star" || token == "pa-star") {
                config.sampler_backend = SamplerBackend::ProposalArrayStar;
            } else if (token == "bus") {
                config.sampler_backend = SamplerBackend::BUS;
            } else if (token == "ft") {
                config.sampler_backend = SamplerBackend::FT;
            } else if (token == "ft_exact" || token == "ft-exact") {
                config.sampler_backend = SamplerBackend::FTExact;
            } else {
                throw std::runtime_error("unknown sampler backend: " + token +
                                         " (supported: rejection,rejection-naive,fenwick,alias,pa,pa_star,bus,ft,ft_exact)");
            }
        } else if (arg == "--update-prob") {
            config.voter_update_prob = std::stod(require_value("--update-prob"));
        } else if (arg == "--edge-prob-mode") {
            const std::string mode = require_value("--edge-prob-mode");
            if (mode == "uniform") {
                config.edge_prob_mode = EdgeProbMode::Uniform;
            } else if (mode == "source-indegree-inverse") {
                config.edge_prob_mode = EdgeProbMode::SourceInDegreeInverse;
            } else if (mode == "powerlaw") {
                config.edge_prob_mode = EdgeProbMode::PowerLaw;
            } else {
                throw std::runtime_error("unknown edge prob mode: " + mode);
            }
        } else if (arg == "--edge-prob-beta") {
            config.edge_prob_beta = std::stod(require_value("--edge-prob-beta"));
        } else if (arg == "--voter-weight-mode") {
            config.voter_weight_mode = require_value("--voter-weight-mode");
            if (config.voter_weight_mode != "probability" && config.voter_weight_mode != "unbounded") {
                throw std::runtime_error("voter-weight-mode must be probability or unbounded");
            }
        } else if (arg == "--voter-sample-timing") {
            config.voter_sample_timing = require_value("--voter-sample-timing");
            if (config.voter_sample_timing != "batch" && config.voter_sample_timing != "per-draw") {
                throw std::runtime_error("voter-sample-timing must be batch or per-draw");
            }
        } else if (arg == "--voter-workload-mode") {
            config.voter_workload_mode = require_value("--voter-workload-mode");
            if (config.voter_workload_mode != "simulation" && config.voter_workload_mode != "fixed") {
                throw std::runtime_error("voter-workload-mode must be simulation or fixed");
            }
        } else if (arg == "--voter-sampler-counters") {
            const std::string value = require_value("--voter-sampler-counters");
            if (value != "0" && value != "1") {
                throw std::invalid_argument("--voter-sampler-counters must be 0 or 1");
            }
            config.voter_sampler_counters = value == "1";
        } else if (arg == "--voter-execution-mode") {
            config.voter_execution_mode = require_value("--voter-execution-mode");
            if (config.voter_execution_mode != "staged" && config.voter_execution_mode != "interleaved") {
                throw std::runtime_error("voter-execution-mode must be staged or interleaved");
            }
        } else if (arg == "--power-alpha") {
            config.power_alpha = std::stod(require_value("--power-alpha"));
        } else if (arg == "--dynamic-mode") {
            config.dynamic_mode = require_value("--dynamic-mode");
        } else if (arg == "--dynamic-prob") {
            config.dynamic_prob = std::stod(require_value("--dynamic-prob"));
        } else if (arg == "--dynamic-batch-size") {
            config.dynamic_batch_size = static_cast<std::size_t>(std::stoull(require_value("--dynamic-batch-size")));
        } else if (arg == "--dynamic-weight-range") {
            config.dynamic_weight_range = std::stod(require_value("--dynamic-weight-range"));
        } else if (arg == "--weak-stop") {
            config.enable_weak_stop = true;
        } else if (arg == "--weak-rate") {
            config.weak_rate_threshold = std::stod(require_value("--weak-rate"));
            config.enable_weak_stop = true;
        } else if (arg == "--graph-type") {
            const std::string type = require_value("--graph-type");
            if (type == "grid") {
                config.graph_type = GraphGenerator::Grid;
            } else if (type == "er" || type == "erdos") {
                config.graph_type = GraphGenerator::ErdosRenyi;
            } else if (type == "ba") {
                config.graph_type = GraphGenerator::BarabasiAlbert;
            } else {
                throw std::runtime_error("unknown graph type: " + type);
            }
        } else if (arg == "--invert-graph") {
            config.invert_graph = true;
        } else if (arg == "--no-invert-graph") {
            config.invert_graph = false;
        } else if (arg == "--grid-width") {
            config.grid_width = static_cast<std::size_t>(std::stoull(require_value("--grid-width")));
        } else if (arg == "--grid-height") {
            config.grid_height = static_cast<std::size_t>(std::stoull(require_value("--grid-height")));
        } else if (arg == "--er-n") {
            config.er_nodes = static_cast<std::size_t>(std::stoull(require_value("--er-n")));
        } else if (arg == "--er-p") {
            config.er_probability = std::stod(require_value("--er-p"));
        } else if (arg == "--ba-n") {
            config.ba_nodes = static_cast<std::size_t>(std::stoull(require_value("--ba-n")));
        } else if (arg == "--ba-m") {
            config.ba_m = static_cast<std::size_t>(std::stoull(require_value("--ba-m")));
        } else if (arg == "--graph-seed") {
            config.graph_seed = static_cast<std::uint64_t>(std::stoull(require_value("--graph-seed")));
        } else if (arg == "--strategy-count") {
            config.strategy_count = static_cast<std::size_t>(std::stoull(require_value("--strategy-count")));
            config.strategy_count_overridden = true;
        } else if (arg == "--init-strategy") {
            const std::string mode_raw = require_value("--init-strategy");
            std::string mode = mode_raw;
            std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (mode == "random") {
                config.initial_strategy_mode = InitialStrategyMode::Random;
                config.initial_strategy_weights.clear();
            } else if (mode == "cluster") {
                config.initial_strategy_mode = InitialStrategyMode::Cluster;
                config.initial_strategy_weights.clear();
            } else if (mode.rfind("ratio:", 0) == 0) {
                const std::string spec = mode_raw.substr(mode_raw.find(':') + 1);
                config.initial_strategy_mode = InitialStrategyMode::Ratio;
                config.initial_strategy_weights = parse_ratio_weights(spec);
            } else {
                throw std::runtime_error("unknown initial strategy mode: " + mode_raw);
            }
        } else if (arg == "--mutation-rate") {
            config.mutation_rate = std::stod(require_value("--mutation-rate"));
        } else if (arg == "--weight-perturb-prob") {
            config.weight_perturb_prob = std::stod(require_value("--weight-perturb-prob"));
        } else if (arg == "--weight-perturb-scale") {
            config.weight_perturb_scale = std::stod(require_value("--weight-perturb-scale"));
        } else if (arg == "--event-log") {
            config.event_log_path = require_value("--event-log");
        } else if (arg == "--event-log-stride") {
            config.event_log_stride = std::max<std::size_t>(
                1, static_cast<std::size_t>(std::stoull(require_value("--event-log-stride"))));
        } else if (arg == "--profile") {
            config.profile.enabled = true;
            const std::string mode = require_value("--profile");
            config.profile.profiler_path = mode;
        } else if (arg == "--da-diagnostics") {
            config.da_diagnostics = parse_da_diagnostics(require_value("--da-diagnostics"));
        } else if (arg == "--cpu-timing") {
            config.cpu_timing = worker_cpu::parse_enabled(require_value("--cpu-timing"));
        } else if (arg == "--egt-event-timing") {
            config.egt_event_timing = worker_cpu::parse_enabled(require_value("--egt-event-timing"));
        } else if (arg == "--egt-sampler-counters") {
            config.egt_sampler_counters = worker_cpu::parse_enabled(require_value("--egt-sampler-counters"));
        } else if (arg == "--egt-invariants") {
            config.enable_asserts = worker_cpu::parse_enabled(require_value("--egt-invariants"));
        } else if (arg == "--egt-rng-mode") {
            config.egt_rng_mode = require_value("--egt-rng-mode");
            if (config.egt_rng_mode != "independent" && config.egt_rng_mode != "legacy") {
                throw std::runtime_error("egt-rng-mode must be independent or legacy");
            }
        } else if (arg == "--disable-asserts") {
            config.enable_asserts = false;
        } else if (arg == "--update-mode") {
            const std::string mode = require_value("--update-mode");
            if (mode == "async" || mode == "AsyncSingle") {
                config.update_mode = UpdateMode::AsyncSingle;
            } else if (mode == "ksync" || mode == "KSync") {
                config.update_mode = UpdateMode::KSync;
            } else {
                throw std::runtime_error("unknown update mode: " + mode);
            }
        } else if (arg == "--k-sync-events") {
            config.k_sync_events = static_cast<std::size_t>(std::stoull(require_value("--k-sync-events")));
        } else if (arg == "--cmd-log") {
            config.command_log_path = require_value("--cmd-log");
        } else if (arg == "--stop-log") {
            config.stop_log_path = require_value("--stop-log");
        } else if (arg == "--rejection-max-attempts") {
            config.rejection_max_attempts = std::max(1, std::stoi(require_value("--rejection-max-attempts")));
        } else if (arg == "--alias-max-retries") {
            throw std::runtime_error("--alias-max-retries is no longer supported; DA retries until acceptance");
        } else if (arg == "--utility-aggregation") {
            const std::string mode = require_value("--utility-aggregation");
            if (mode == "average") {
                config.utility_aggregation = UtilityAggregation::Average;
            } else if (mode == "sum") {
                config.utility_aggregation = UtilityAggregation::Sum;
            } else {
                throw std::runtime_error("unknown utility aggregation: " + mode);
            }
        } else if (arg == "--utility-transform") {
            const std::string mode = require_value("--utility-transform");
            if (mode == "none") {
                config.utility_transform = UtilityTransform::None;
            } else if (mode == "log1p") {
                config.utility_transform = UtilityTransform::Log1p;
            } else {
                throw std::runtime_error("unknown utility transform: " + mode);
            }
        } else if (arg == "--sigma-rule") {
            const std::string mode = require_value("--sigma-rule");
            if (mode == "fermi") {
                config.sigma_rule = SigmaRuleType::Fermi;
            } else if (mode == "linear") {
                config.sigma_rule = SigmaRuleType::Linear;
            } else if (mode == "exp") {
                config.sigma_rule = SigmaRuleType::Exp;
            } else if (mode == "rectifier") {
                config.sigma_rule = SigmaRuleType::Rectifier;
            } else {
                throw std::runtime_error("unknown sigma rule: " + mode);
            }
        } else if (arg == "--stable-window") {
            config.stable_window = static_cast<std::size_t>(std::stoull(require_value("--stable-window")));
        } else if (arg == "--stable-delta") {
            config.stable_delta = std::stod(require_value("--stable-delta"));
        } else if (arg == "--zero-rate-grace") {
            config.zero_rate_grace = static_cast<std::size_t>(std::stoull(require_value("--zero-rate-grace")));
        }
    }
    config.er_probability = std::clamp(config.er_probability, 0.0, 1.0);
    config.mutation_rate = std::clamp(config.mutation_rate, 0.0, 1.0);
    config.weight_perturb_prob = std::clamp(config.weight_perturb_prob, 0.0, 1.0);
    if (config.k_sync_events == 0) {
        config.k_sync_events = 1;
    }
    if (!config.payoff_matrix_inline.empty() && !config.payoff_path.empty()) {
        throw std::runtime_error("Specify either --payoff or --payoff-matrix, not both.");
    }
    return config;
}
