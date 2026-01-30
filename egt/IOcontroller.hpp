#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>
#include <limits>

#include "commonStructure.h"
#include "argument.hpp"

struct GraphInput {
    std::size_t node_count{0};
    std::vector<std::pair<NodeId, NodeId>> edges;
};

inline double compute_auto_beta(const GraphInput& graph,
                                const PayoffMatrix& payoff,
                                UtilityAggregation aggregation,
                                UtilityTransform transform,
                                SigmaRuleType sigma_rule) {
    if (graph.node_count == 0 || payoff.strategy_count == 0) {
        return 1.0;
    }
    std::vector<std::size_t> out_degree(graph.node_count, 0);
    for (const auto& edge : graph.edges) {
        if (edge.first < out_degree.size()) {
            ++out_degree[edge.first];
        }
    }
    const double neg_inf = -std::numeric_limits<double>::infinity();
    const double pos_inf = std::numeric_limits<double>::infinity();
    std::vector<double> max_payoff(payoff.strategy_count, neg_inf);
    std::vector<double> min_payoff(payoff.strategy_count, pos_inf);
    for (std::size_t i = 0; i < payoff.strategy_count; ++i) {
        for (std::size_t j = 0; j < payoff.strategy_count; ++j) {
            const double value = payoff.values[i * payoff.strategy_count + j];
            max_payoff[i] = std::max(max_payoff[i], value);
            min_payoff[i] = std::min(min_payoff[i], value);
        }
    }
    auto transform_value = [&](double value) {
        if (transform == UtilityTransform::Log1p) {
            const double min_value = -1.0 + 1e-30;
            if (value < min_value) {
                value = min_value;
            }
            return std::log1p(value);
        }
        return value;
    };
    double global_max = neg_inf;
    double global_min = pos_inf;
    for (std::size_t node = 0; node < graph.node_count; ++node) {
        const std::size_t degree = out_degree[node];
        for (std::size_t strategy = 0; strategy < payoff.strategy_count; ++strategy) {
            double best = 0.0;
            double worst = 0.0;
            if (degree > 0) {
                if (aggregation == UtilityAggregation::Sum) {
                    best = static_cast<double>(degree) * max_payoff[strategy];
                    worst = static_cast<double>(degree) * min_payoff[strategy];
                } else {
                    best = max_payoff[strategy];
                    worst = min_payoff[strategy];
                }
            }
            const double best_t = transform_value(best);
            const double worst_t = transform_value(worst);
            global_max = std::max(global_max, best_t);
            global_min = std::min(global_min, worst_t);
        }
    }
    if (!std::isfinite(global_max) || !std::isfinite(global_min)) {
        return 1.0;
    }
    const double delta = global_max - global_min;
    if (delta <= 0.0) {
        return 1.0;
    }
    const double max_abs = delta;
    double scale = 1.0;
    switch (sigma_rule) {
        case SigmaRuleType::Linear:
            scale = 0.5;
            break;
        default:
            scale = 1.0;
            break;
    }
    return scale / max_abs;
}

namespace io_detail {

inline PayoffMatrix build_matrix_from_rows(const std::vector<std::vector<double>>& rows) {
    if (rows.empty()) {
        throw std::runtime_error("payoff matrix is empty");
    }
    const std::size_t size = rows.size();
    for (const auto& row : rows) {
        if (row.size() != size) {
            throw std::runtime_error("payoff matrix must be square");
        }
    }
    PayoffMatrix matrix;
    matrix.strategy_count = size;
    matrix.values.reserve(size * size);
    for (const auto& row : rows) {
        matrix.values.insert(matrix.values.end(), row.begin(), row.end());
    }
    return matrix;
}

inline std::vector<std::vector<double>> parse_rows_from_text(std::string text) {
    for (char& ch : text) {
        if (ch == ';' || ch == '|' || ch == '\r') {
            ch = '\n';
        } else if (ch == ',') {
            ch = ' ';
        }
    }
    std::istringstream stream(text);
    std::string line;
    std::vector<std::vector<double>> rows;
    while (std::getline(stream, line)) {
        std::istringstream row_stream(line);
        std::vector<double> row;
        double value = 0.0;
        while (row_stream >> value) {
            row.push_back(value);
        }
        if (!row.empty()) {
            rows.push_back(std::move(row));
        }
    }
    return rows;
}

inline PayoffMatrix parse_matrix_text(const std::string& text) {
    auto rows = parse_rows_from_text(text);
    return build_matrix_from_rows(rows);
}

inline PayoffMatrix parse_matrix_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open payoff file: " + path);
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    return parse_matrix_text(buffer.str());
}

inline GraphInput load_graph_from_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open graph file: " + path);
    }
    GraphInput graph;
    std::string line;
    std::size_t max_node = 0;
    bool any_edge = false;
    while (std::getline(in, line)) {
        std::string trimmed = line;
        const std::size_t hash_pos = trimmed.find('#');
        if (hash_pos != std::string::npos) {
            trimmed.erase(hash_pos);
        }
        for (char& ch : trimmed) {
            if (ch == ',' || ch == '\t') {
                ch = ' ';
            }
        }
        std::istringstream row(trimmed);
        long long u = -1;
        long long v = -1;
        if (!(row >> u >> v)) {
            continue;
        }
        if (u < 0 || v < 0) {
            throw std::runtime_error("graph file contains negative node id");
        }
        if (u > std::numeric_limits<NodeId>::max() ||
            v > std::numeric_limits<NodeId>::max()) {
            throw std::runtime_error("graph node id exceeds NodeId range");
        }
        graph.edges.emplace_back(static_cast<NodeId>(u), static_cast<NodeId>(v));
        max_node = std::max<std::size_t>(max_node, static_cast<std::size_t>(std::max(u, v)));
        any_edge = true;
    }
    if (!any_edge) {
        throw std::runtime_error("graph file is empty or invalid: " + path);
    }
    graph.node_count = max_node + 1;
    return graph;
}

} // namespace io_detail

class IOController {
public:
    GraphInput load_graph(const SimulationConfig& config) const {
        GraphInput graph;
        if (!config.graph_path.empty()) {
            graph = io_detail::load_graph_from_file(config.graph_path);
        } else {
            std::mt19937_64 rng(config.graph_seed);

            switch (config.graph_type) {
                case GraphGenerator::Grid: {
                    const std::size_t width = config.grid_width > 0 ? config.grid_width : 50;
                    const std::size_t height = config.grid_height > 0 ? config.grid_height : width;
                    graph.node_count = width * height;
                    graph.edges.reserve(graph.node_count * 4);
                    auto node_id = [width](std::size_t x, std::size_t y) {
                        return static_cast<NodeId>(y * width + x);
                    };
                    for (std::size_t y = 0; y < height; ++y) {
                        for (std::size_t x = 0; x < width; ++x) {
                            const NodeId current = node_id(x, y);
                            if (x + 1 < width) {
                                const NodeId right = node_id(x + 1, y);
                                graph.edges.emplace_back(current, right);
                                graph.edges.emplace_back(right, current);
                            }
                            if (y + 1 < height) {
                                const NodeId down = node_id(x, y + 1);
                                graph.edges.emplace_back(current, down);
                                graph.edges.emplace_back(down, current);
                            }
                        }
                    }
                    break;
                }
                case GraphGenerator::ErdosRenyi: {
                    const std::size_t n = config.er_nodes > 0 ? config.er_nodes : 100;
                    graph.node_count = n;
                    std::uniform_real_distribution<double> dist(0.0, 1.0);
                    const double p = std::clamp(config.er_probability, 0.0, 1.0);
                    for (std::size_t i = 0; i < n; ++i) {
                        for (std::size_t j = 0; j < n; ++j) {
                            if (i == j) {
                                continue;
                            }
                            if (dist(rng) < p) {
                                graph.edges.emplace_back(static_cast<NodeId>(i), static_cast<NodeId>(j));
                            }
                        }
                    }
                    break;
                }
                case GraphGenerator::BarabasiAlbert: {
                    const std::size_t n = config.ba_nodes > 0 ? config.ba_nodes : 200;
                    std::size_t m = config.ba_m > 0 ? config.ba_m : 2;
                    if (m >= n) {
                        m = n - 1;
                    }
                    const std::size_t initial = std::max<std::size_t>(m + 1, 2);
                    graph.node_count = n;
                    std::vector<std::size_t> degree(n, 0);

                    for (std::size_t i = 0; i < initial; ++i) {
                        for (std::size_t j = 0; j < initial; ++j) {
                            if (i == j) {
                                continue;
                            }
                            graph.edges.emplace_back(static_cast<NodeId>(i), static_cast<NodeId>(j));
                            ++degree[i];
                        }
                    }

                    for (std::size_t node = initial; node < n; ++node) {
                        std::discrete_distribution<std::size_t> dist(degree.begin(), degree.begin() + node);
                        std::vector<std::size_t> targets;
                        targets.reserve(m);
                        while (targets.size() < m) {
                            const std::size_t candidate = dist(rng);
                            if (std::find(targets.begin(), targets.end(), candidate) == targets.end()) {
                                targets.push_back(candidate);
                            }
                        }
                        for (std::size_t target : targets) {
                            graph.edges.emplace_back(static_cast<NodeId>(node), static_cast<NodeId>(target));
                            graph.edges.emplace_back(static_cast<NodeId>(target), static_cast<NodeId>(node));
                            ++degree[node];
                            ++degree[target];
                        }
                    }
                    break;
                }
                case GraphGenerator::Custom:
                default: {
                    graph.node_count = 3;
                    graph.edges = {
                        {NodeId{0}, NodeId{1}},
                        {NodeId{1}, NodeId{2}},
                        {NodeId{2}, NodeId{0}}
                    };
                    break;
                }
            }
        }

        if (config.invert_graph) {
            for (auto& edge : graph.edges) {
                std::swap(edge.first, edge.second);
            }
        }
        return graph;
    }

    InitialState load_initial_state(const SimulationConfig& config, std::size_t node_count) const {
        InitialState state;
        PayoffMatrix custom_matrix;
        bool has_custom_matrix = false;
        if (!config.payoff_matrix_inline.empty()) {
            custom_matrix = io_detail::parse_matrix_text(config.payoff_matrix_inline);
            has_custom_matrix = true;
        } else if (!config.payoff_path.empty()) {
            custom_matrix = io_detail::parse_matrix_file(config.payoff_path);
            has_custom_matrix = true;
        }

        std::size_t strategy_count = std::max<std::size_t>(2, config.strategy_count);
        if (has_custom_matrix) {
            if (custom_matrix.strategy_count == 0) {
                throw std::runtime_error("payoff matrix must have at least one row");
            }
            if (config.strategy_count_overridden && custom_matrix.strategy_count != config.strategy_count) {
                throw std::runtime_error("payoff matrix dimension does not match --strategy-count");
            }
            strategy_count = custom_matrix.strategy_count;
        }
        if (config.initial_strategy_mode == InitialStrategyMode::Ratio) {
            const std::size_t ratio_count = config.initial_strategy_weights.size();
            if (ratio_count == 0) {
                throw std::runtime_error("ratio init strategy requires non-empty weights");
            }
            if (!has_custom_matrix && !config.strategy_count_overridden) {
                strategy_count = ratio_count;
            } else if (ratio_count != strategy_count) {
                throw std::runtime_error("ratio init strategy weights count does not match strategy_count");
            }
        }

        state.strategy_count = strategy_count;
        state.strategies.resize(node_count, StrategyId{0});

        std::mt19937_64 rng(config.rng_seed);
        switch (config.initial_strategy_mode) {
            case InitialStrategyMode::Random: {
                std::uniform_int_distribution<std::size_t> dist(0, state.strategy_count - 1);
                for (std::size_t node = 0; node < node_count; ++node) {
                    state.strategies[node] = static_cast<StrategyId>(dist(rng));
                }
                break;
            }
            case InitialStrategyMode::Cluster: {
                if (state.strategy_count == 1) {
                    break;
                }
                const std::size_t cluster_size = node_count / state.strategy_count;
                std::size_t index = 0;
                for (std::size_t strat = 0; strat < state.strategy_count; ++strat) {
                    const std::size_t limit = (strat + 1 == state.strategy_count)
                                                  ? node_count
                                                  : std::min(node_count, index + cluster_size);
                    for (; index < limit; ++index) {
                        state.strategies[index] = static_cast<StrategyId>(strat);
                    }
                }
                break;
            }
            case InitialStrategyMode::Ratio: {
                std::vector<double> weights = config.initial_strategy_weights;
                double total = 0.0;
                for (double w : weights) {
                    if (w < 0.0) {
                        throw std::runtime_error("ratio weights must be non-negative");
                    }
                    total += w;
                }
                if (total <= 0.0) {
                    throw std::runtime_error("ratio weights must sum to a positive value");
                }
                for (double& w : weights) {
                    w /= total;
                }
                std::discrete_distribution<std::size_t> dist(weights.begin(), weights.end());
                for (std::size_t node = 0; node < node_count; ++node) {
                    const std::size_t strat = dist(rng);
                    if (strat >= state.strategy_count) {
                        throw std::runtime_error("ratio distribution produced invalid strategy index");
                    }
                    state.strategies[node] = static_cast<StrategyId>(strat);
                }
                break;
            }
        }

        if (has_custom_matrix) {
            state.payoff = std::move(custom_matrix);
            return state;
        }

        if (state.strategy_count == 2) {
            state.payoff = PayoffMatrix::make_two_strategy(1.0, 0.0, 0.0, 1.0);
        } else if (state.strategy_count == 3) {
            state.payoff = PayoffMatrix::make_three_strategy(
                std::array<double, 9>{0.0, -1.0, 1.0,
                                      1.0, 0.0, -1.0,
                                      -1.0, 1.0, 0.0});
        } else {
            state.payoff.strategy_count = state.strategy_count;
            state.payoff.values.assign(state.strategy_count * state.strategy_count, 0.0);
            for (std::size_t i = 0; i < state.strategy_count; ++i) {
                state.payoff.values[i * state.strategy_count + i] = 1.0;
            }
        }

        return state;
    }
};
