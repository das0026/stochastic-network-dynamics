#include "argument.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <string_view>

namespace {

std::string trim_copy(std::string_view view) {
    while (!view.empty() && std::isspace(static_cast<unsigned char>(view.front()))) {
        view.remove_prefix(1);
    }
    while (!view.empty() && std::isspace(static_cast<unsigned char>(view.back()))) {
        view.remove_suffix(1);
    }
    return std::string(view);
}

void apply_kv(SimulationConfig& config, const std::string& key, const std::string& value) {
    auto to_bool = [](const std::string& v) {
        if (v == "true" || v == "1" || v == "yes" || v == "on") {
            return true;
        }
        if (v == "false" || v == "0" || v == "no" || v == "off") {
            return false;
        }
        throw std::runtime_error("invalid boolean value: " + v);
    };

    const std::string lower_key = [&] {
        std::string out = key;
        std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
        return out;
    }();

    if (lower_key == "beta") {
        config.beta = std::stod(value);
    } else if (lower_key == "beta_mode" || lower_key == "beta-mode") {
        if (value == "auto" || value == "Auto") {
            config.beta_mode = BetaMode::Auto;
        } else {
            config.beta_mode = BetaMode::Fixed;
        }
    } else if (lower_key == "rng_seed" || lower_key == "rng-seed") {
        config.rng_seed = static_cast<std::uint32_t>(std::stoul(value));
        config.egt_stream_seed = config.rng_seed;
    } else if (lower_key == "graph_type" || lower_key == "graph-type") {
        if (value == "grid") {
            config.graph_type = GraphGenerator::Grid;
        } else if (value == "er" || value == "erdos") {
            config.graph_type = GraphGenerator::ErdosRenyi;
        } else if (value == "ba") {
            config.graph_type = GraphGenerator::BarabasiAlbert;
        } else {
            config.graph_type = GraphGenerator::Custom;
        }
    } else if (lower_key == "grid_width") {
        config.grid_width = static_cast<std::size_t>(std::stoull(value));
    } else if (lower_key == "grid_height") {
        config.grid_height = static_cast<std::size_t>(std::stoull(value));
    } else if (lower_key == "er_n" || lower_key == "er-n") {
        config.er_nodes = static_cast<std::size_t>(std::stoull(value));
    } else if (lower_key == "er_p" || lower_key == "er-p") {
        config.er_probability = std::stod(value);
    } else if (lower_key == "ba_n" || lower_key == "ba-n") {
        config.ba_nodes = static_cast<std::size_t>(std::stoull(value));
    } else if (lower_key == "ba_m" || lower_key == "ba-m") {
        config.ba_m = static_cast<std::size_t>(std::stoull(value));
    } else if (lower_key == "invert_graph" || lower_key == "invert-graph") {
        config.invert_graph = to_bool(value);
    } else if (lower_key == "selection_mode" || lower_key == "selection-mode") {
        if (value == "node") {
            config.selection_mode = EdgeSelectionMode::NodeUniform;
        } else if (value == "edge") {
            config.selection_mode = EdgeSelectionMode::EdgeUniform;
        } else if (value == "weighted") {
            config.selection_mode = EdgeSelectionMode::EdgeWeighted;
        }
    } else if (lower_key == "samplers") {
        // Accept first token from comma-separated list for single-run binaries.
        std::string first = value;
        const std::size_t comma = value.find(',');
        if (comma != std::string::npos) {
            first = value.substr(0, comma);
        }
        if (first == "rejection") {
            config.sampler_backend = SamplerBackend::Rejection;
        } else if (first == "fenwick") {
            config.sampler_backend = SamplerBackend::Fenwick;
        } else if (first == "alias") {
            config.sampler_backend = SamplerBackend::DynamicAlias;
        } else if (first == "rejection-naive") {
            config.sampler_backend = SamplerBackend::RejectionNaive;
        } else if (first == "pa") {
            config.sampler_backend = SamplerBackend::ProposalArray;
        } else if (first == "pa_star" || first == "pa-star") {
            config.sampler_backend = SamplerBackend::ProposalArrayStar;
        } else if (first == "bus") {
            config.sampler_backend = SamplerBackend::BUS;
        } else if (first == "ft") {
            config.sampler_backend = SamplerBackend::FT;
        } else if (first == "ft_exact" || first == "ft-exact") {
            config.sampler_backend = SamplerBackend::FTExact;
        }
    } else if (lower_key == "max_steps" || lower_key == "max-steps" ||
               lower_key == "max_events" || lower_key == "max-events") {
        config.max_steps = static_cast<std::uint64_t>(std::stoull(value));
    } else if (lower_key == "weak_rate" || lower_key == "weak-rate") {
        config.weak_rate_threshold = std::stod(value);
        config.enable_weak_stop = true;
    } else if (lower_key == "weak_stop" || lower_key == "weak-stop") {
        config.enable_weak_stop = to_bool(value);
    } else if (lower_key == "strategy_count" || lower_key == "strategy-count") {
        config.strategy_count = static_cast<std::size_t>(std::stoull(value));
        config.strategy_count_overridden = true;
    } else if (lower_key == "init_strategy" || lower_key == "init-strategy") {
        std::string lower_value = value;
        std::transform(lower_value.begin(), lower_value.end(), lower_value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower_value == "random") {
            config.initial_strategy_mode = InitialStrategyMode::Random;
            config.initial_strategy_weights.clear();
        } else if (lower_value == "cluster") {
            config.initial_strategy_mode = InitialStrategyMode::Cluster;
            config.initial_strategy_weights.clear();
        } else if (lower_value.rfind("ratio:", 0) == 0) {
            config.initial_strategy_mode = InitialStrategyMode::Ratio;
            config.initial_strategy_weights = parse_ratio_weights(value.substr(value.find(':') + 1));
        }
    } else if (lower_key == "mutation_rate" || lower_key == "mutation-rate") {
        config.mutation_rate = std::stod(value);
    } else if (lower_key == "weight_perturb_prob" || lower_key == "weight-perturb-prob") {
        config.weight_perturb_prob = std::stod(value);
    } else if (lower_key == "weight_perturb_scale" || lower_key == "weight-perturb-scale") {
        config.weight_perturb_scale = std::stod(value);
    } else if (lower_key == "event_log" || lower_key == "event-log") {
        config.event_log_path = value;
    } else if (lower_key == "event_log_stride" || lower_key == "event-log-stride") {
        config.event_log_stride = std::max<std::size_t>(1, static_cast<std::size_t>(std::stoull(value)));
    } else if (lower_key == "profile" || lower_key == "profile_path") {
        config.profile.enabled = true;
        config.profile.profiler_path = value;
    } else if (lower_key == "da_diagnostics" || lower_key == "da-diagnostics") {
        config.da_diagnostics = to_bool(value);
    } else if (lower_key == "cpu_timing" || lower_key == "cpu-timing") {
        config.cpu_timing = to_bool(value);
    } else if (lower_key == "egt_event_timing" || lower_key == "egt-event-timing") {
        config.egt_event_timing = to_bool(value);
    } else if (lower_key == "egt_sampler_counters" || lower_key == "egt-sampler-counters") {
        config.egt_sampler_counters = to_bool(value);
    } else if (lower_key == "egt_invariants" || lower_key == "egt-invariants") {
        config.enable_asserts = to_bool(value);
    } else if (lower_key == "egt_rng_mode" || lower_key == "egt-rng-mode") {
        if (value != "independent" && value != "legacy") {
            throw std::runtime_error("egt-rng-mode must be independent or legacy");
        }
        config.egt_rng_mode = value;
    } else if (lower_key == "voter_weight_mode" || lower_key == "voter-weight-mode") {
        config.voter_weight_mode = value;
    } else if (lower_key == "voter_sample_timing" || lower_key == "voter-sample-timing") {
        config.voter_sample_timing = value;
    } else if (lower_key == "voter_workload_mode" || lower_key == "voter-workload-mode") {
        config.voter_workload_mode = value;
    } else if (lower_key == "voter_sampler_counters" || lower_key == "voter-sampler-counters") {
        config.voter_sampler_counters = to_bool(value);
    } else if (lower_key == "voter_execution_mode" || lower_key == "voter-execution-mode") {
        config.voter_execution_mode = value;
    } else if (lower_key == "disable_asserts" || lower_key == "enable_asserts") {
        config.enable_asserts = (lower_key == "enable_asserts") ? to_bool(value) : !to_bool(value);
    } else if (lower_key == "update_mode" || lower_key == "update-mode") {
        std::string lower_value = value;
        std::transform(lower_value.begin(),
                       lower_value.end(),
                       lower_value.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower_value == "async" || lower_value == "asyncsingle") {
            config.update_mode = UpdateMode::AsyncSingle;
        } else if (lower_value == "ksync") {
            config.update_mode = UpdateMode::KSync;
        } else {
            throw std::runtime_error("invalid update_mode: " + value);
        }
    } else if (lower_key == "k_sync_events" || lower_key == "k-sync-events") {
        config.k_sync_events = static_cast<std::size_t>(std::stoull(value));
        if (config.k_sync_events == 0) {
            config.k_sync_events = 1;
        }
    } else if (lower_key == "cmd_log" || lower_key == "cmd-log") {
        config.command_log_path = value;
    } else if (lower_key == "stop_log" || lower_key == "stop-log") {
        config.stop_log_path = value;
    } else if (lower_key == "rejection_max_attempts" || lower_key == "rejection-max-attempts") {
        config.rejection_max_attempts = std::max(1, std::stoi(value));
    } else if (lower_key == "alias_max_retries" || lower_key == "alias-max-retries") {
        throw std::runtime_error("alias_max_retries is no longer supported; DA retries until acceptance");
    } else if (lower_key == "utility_aggregation" || lower_key == "utility-aggregation") {
        if (value == "average") {
            config.utility_aggregation = UtilityAggregation::Average;
        } else if (value == "sum") {
            config.utility_aggregation = UtilityAggregation::Sum;
        } else {
            throw std::runtime_error("invalid utility aggregation: " + value);
        }
    } else if (lower_key == "utility_transform" || lower_key == "utility-transform") {
        if (value == "none") {
            config.utility_transform = UtilityTransform::None;
        } else if (value == "log1p") {
            config.utility_transform = UtilityTransform::Log1p;
        } else {
            throw std::runtime_error("invalid utility transform: " + value);
        }
    } else if (lower_key == "sigma_rule" || lower_key == "sigma-rule") {
        if (value == "fermi") {
            config.sigma_rule = SigmaRuleType::Fermi;
        } else if (value == "linear") {
            config.sigma_rule = SigmaRuleType::Linear;
        } else if (value == "exp") {
            config.sigma_rule = SigmaRuleType::Exp;
        } else if (value == "rectifier") {
            config.sigma_rule = SigmaRuleType::Rectifier;
        } else {
            throw std::runtime_error("invalid sigma rule: " + value);
        }
    } else if (lower_key == "stable_window" || lower_key == "stable-window") {
        config.stable_window = static_cast<std::size_t>(std::stoull(value));
    } else if (lower_key == "stable_delta" || lower_key == "stable-delta") {
        config.stable_delta = std::stod(value);
    } else if (lower_key == "zero_rate_grace" || lower_key == "zero-rate-grace") {
        config.zero_rate_grace = static_cast<std::size_t>(std::stoull(value));
    } else if (lower_key == "payoff_matrix" || lower_key == "payoff-matrix") {
        config.payoff_matrix_inline = value;
    }
}

} // namespace

void parse_config_yaml(const std::string& text, SimulationConfig& config) {
    std::istringstream stream(text);
    std::string line;
    while (std::getline(stream, line)) {
        const auto comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line = line.substr(0, comment_pos);
        }
        const auto sep = line.find(':');
        if (sep == std::string::npos) {
            continue;
        }
        std::string key = trim_copy(std::string_view(line.data(), sep));
        std::string value = trim_copy(std::string_view(line.data() + sep + 1, line.size() - sep - 1));
        if (key.empty() || value.empty()) {
            continue;
        }
        apply_kv(config, key, value);
    }
}

void parse_config_json(const std::string& text, SimulationConfig& config) {
    enum class State { Idle, InString, InKey, InValue };
    std::string key, value;
    bool in_string = false;
    bool escape = false;
    bool reading_key = true;

    std::string current;
    for (char ch : text) {
        if (escape) {
            current.push_back(ch);
            escape = false;
            continue;
        }
        if (ch == '\\') {
            escape = true;
            continue;
        }
        if (ch == '"') {
            in_string = !in_string;
            if (!in_string) {
                if (reading_key) {
                    key = trim_copy(current);
                    reading_key = false;
                } else {
                    value = trim_copy(current);
                }
                current.clear();
            }
            continue;
        }
        if (in_string) {
            current.push_back(ch);
            continue;
        }
        if (ch == ':' || ch == ',' || ch == '}' || ch == '{' || std::isspace(static_cast<unsigned char>(ch))) {
            if (!current.empty()) {
                if (reading_key) {
                    key = trim_copy(current);
                    reading_key = false;
                } else {
                    value = trim_copy(current);
                }
                current.clear();
            }
            if (ch == ',' || ch == '}') {
                if (!key.empty()) {
                    apply_kv(config, key, value);
                    key.clear();
                    value.clear();
                }
                reading_key = true;
            }
            continue;
        }
        current.push_back(ch);
    }
    if (!key.empty()) {
        apply_kv(config, key, value);
    }
}
