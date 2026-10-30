#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "commonStructure.h"
#include "graphBase.hpp"

class StrategySet {
public:
    StrategySet() = default;

    void bind(GraphState* graph, std::size_t strategy_count) {
        graph_ = graph;
        strategy_count_ = strategy_count;
    }

    std::size_t strategy_count() const {
        return strategy_count_;
    }

    std::size_t size() const {
        return graph_ ? graph_->node_count() : 0u;
    }

    StrategyId get(NodeId node) const {
        return graph_ ? graph_->strategy(node) : StrategyId{0};
    }

    void set(NodeId node, StrategyId strategy) {
        if (!graph_) {
            return;
        }
        graph_->set_strategy(node, strategy);
    }

    void assign_all(const std::vector<StrategyId>& strategies) {
        if (!graph_) {
            return;
        }
        const std::size_t limit = std::min<std::size_t>(strategies.size(), graph_->node_count());
        for (std::size_t node = 0; node < limit; ++node) {
            graph_->set_strategy(static_cast<NodeId>(node), strategies[node]);
        }
    }

    bool validate() const {
        if (!graph_) {
            return false;
        }
        for (NodeId node = 0; node < graph_->node_count(); ++node) {
            const StrategyId strategy = graph_->strategy(node);
            if (static_cast<std::size_t>(strategy) >= strategy_count_) {
                return false;
            }
        }
        return true;
    }

private:
    GraphState* graph_{nullptr};
    std::size_t strategy_count_{0};
};

class PayoffCache {
public:
    void configure(std::size_t node_count, std::size_t strategy_count) {
        node_count_ = node_count;
        strategy_count_ = strategy_count;
        counts_.assign(node_count_ * strategy_count_, 0);
        utilities_.assign(node_count_, 0.0);
    }

    std::size_t node_count() const {
        return node_count_;
    }

    std::size_t strategy_count() const {
        return strategy_count_;
    }

    void clear() {
        std::fill(counts_.begin(), counts_.end(), 0);
        std::fill(utilities_.begin(), utilities_.end(), 0.0);
    }

    std::uint32_t neighbour_count(NodeId node, StrategyId strategy) const {
        if (node >= node_count_) {
            return 0;
        }
        const std::size_t index = flat_index(node, strategy);
        if (index >= counts_.size()) {
            return 0;
        }
        return counts_[index];
    }

    double utility(NodeId node) const {
        if (node >= node_count_) {
            return 0.0;
        }
        return utilities_[node];
    }

    std::vector<std::uint32_t>& mutable_counts() {
        return counts_;
    }

    std::vector<double>& mutable_utilities() {
        return utilities_;
    }

    std::size_t flat_index(NodeId node, StrategyId strategy) const {
        return static_cast<std::size_t>(node) * strategy_count_ + static_cast<std::size_t>(strategy);
    }

private:
    std::size_t node_count_{0};
    std::size_t strategy_count_{0};
    std::vector<std::uint32_t> counts_;
    std::vector<double> utilities_;
};

class SigmaRule {
public:
    SigmaRule() = default;
    explicit SigmaRule(double beta) : beta_(beta) {}

    void configure(double beta, SigmaRuleType type) {
        beta_ = beta;
        type_ = type;
    }

    void set_beta(double beta) {
        beta_ = beta;
    }

    double beta() const {
        return beta_;
    }

    void set_type(SigmaRuleType type) {
        type_ = type;
    }

    SigmaRuleType type() const {
        return type_;
    }

    double adoption_probability(double ui, double uj) const {
        const double delta = uj - ui;
        switch (type_) {
            case SigmaRuleType::Linear: {
                const double prob = 0.5 + beta_ * delta;
                return std::clamp(prob, 0.0, 1.0);
            }
            case SigmaRuleType::Exp: {
                const double positive = std::max(0.0, delta);
                const double scaled = std::min(beta_ * positive, 60.0);
                const double prob = 1.0 - std::exp(-scaled);
                return std::clamp(prob, 0.0, 1.0);
            }
            case SigmaRuleType::Rectifier: {
                double prob = beta_ * delta;
                if (prob <= 0.0) {
                    return 0.0;
                }
                if (prob >= 1.0) {
                    return 1.0;
                }
                return prob;
            }
            case SigmaRuleType::Fermi:
            default: {
                const double scaled = std::clamp(beta_ * delta, -60.0, 60.0);
                return 1.0 / (1.0 + std::exp(-scaled));
            }
        }
    }

private:
    double beta_{1.0};
    SigmaRuleType type_{SigmaRuleType::Fermi};
};

class SimulationState {
public:
    SimulationState() = default;

    void configure(const InitialState& init,
                   const std::vector<std::pair<NodeId, NodeId>>& edges,
                   double beta,
                   EdgeSelectionMode selection_mode,
                   UtilityAggregation aggregation,
                   UtilityTransform transform,
                   SigmaRuleType sigma_rule_type) {
        const std::size_t node_count = init.strategies.size();
        graph_.reset(node_count, edges);
        for (EdgeId edge = 0; edge < graph_.edge_count(); ++edge) {
            graph_.set_edge_weight(edge, 1.0);
        }

        strategies_.bind(&graph_, init.strategy_count);
        strategies_.assign_all(init.strategies);

        payoff_matrix_ = init.payoff;
        payoff_cache_.configure(node_count, init.strategy_count);
        sigma_.configure(beta, sigma_rule_type);

        selection_mode_ = selection_mode;
        utility_aggregation_ = aggregation;
        utility_transform_ = transform;
        selection_probabilities_.assign(graph_.edge_count(), 0.0);
        compute_selection_probabilities();

        edge_rates_.assign(graph_.edge_count(), 0.0);
        active_positions_.assign(graph_.edge_count(), kInvalidEdgePos);
        active_edges_.clear();
        total_rate_ = 0.0;

        strategy_population_.assign(std::max<std::size_t>(1, init.strategy_count), 0);
        for (NodeId node = 0; node < graph_.node_count(); ++node) {
            const StrategyId strategy = graph_.strategy(node);
            std::size_t idx = static_cast<std::size_t>(strategy);
            if (idx >= strategy_population_.size()) {
                strategy_population_.resize(idx + 1, 0);
            }
            ++strategy_population_[idx];
        }

        initialize_cache();
    }

    GraphState& graph() {
        return graph_;
    }

    const GraphState& graph() const {
        return graph_;
    }

    StrategySet& strategies() {
        return strategies_;
    }

    const StrategySet& strategies() const {
        return strategies_;
    }

    PayoffCache& payoff_cache() {
        return payoff_cache_;
    }

    const PayoffCache& payoff_cache() const {
        return payoff_cache_;
    }

    double sigma_beta() const {
        return sigma_.beta();
    }

    SigmaRule& sigma() {
        return sigma_;
    }

    const SigmaRule& sigma() const {
        return sigma_;
    }

    const PayoffMatrix& payoff_matrix() const {
        return payoff_matrix_;
    }

    const std::vector<std::size_t>& strategy_population() const {
        return strategy_population_;
    }

    double strategy_fraction(StrategyId strategy) const {
        if (graph_.node_count() == 0) {
            return 0.0;
        }
        const std::size_t idx = static_cast<std::size_t>(strategy);
        if (idx >= strategy_population_.size()) {
            return 0.0;
        }
        return static_cast<double>(strategy_population_[idx]) /
               static_cast<double>(graph_.node_count());
    }

    void mutate_node(NodeId node, StrategyId new_strategy, std::vector<EdgeId>* changed_edges = nullptr) {
        const StrategyId current = graph_.strategy(node);
        if (current == new_strategy) {
            return;
        }
        strategies_.set(node, new_strategy);
        on_strategy_adopted(node, current, new_strategy, changed_edges);
    }

    bool update_edge_weight(EdgeId edge, double new_weight) {
        if (edge >= graph_.edge_count()) {
            return false;
        }
        graph_.set_edge_weight(edge, std::max(0.0, new_weight));
        if (selection_mode_ == EdgeSelectionMode::EdgeWeighted) {
            compute_selection_probabilities();
            rebuild_all_rates();
            return true;
        }
        refresh_edge_activity(edge);
        return false;
    }

    void initialize_cache() {
        payoff_cache_.clear();
        if (graph_.node_count() == 0 || strategies_.strategy_count() == 0) {
            return;
        }

        auto& counts = payoff_cache_.mutable_counts();
        auto& utilities = payoff_cache_.mutable_utilities();
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(utilities.begin(), utilities.end(), 0.0);

        for (EdgeId edge = 0; edge < graph_.edge_count(); ++edge) {
            const auto endpoints = graph_.edge_endpoints(edge);
            const StrategyId target_strategy = graph_.strategy(endpoints.second);
            const std::size_t index = payoff_cache_.flat_index(endpoints.first, target_strategy);
            if (index < counts.size()) {
                counts[index] += 1;
            }
        }

        for (NodeId node = 0; node < graph_.node_count(); ++node) {
            recompute_node_utility(node);
        }

        rebuild_all_rates();
    }

    bool validate(std::string* message = nullptr) const {
        if (strategies_.strategy_count() == 0) {
            if (message) {
                *message = "strategy count is zero";
            }
            return false;
        }
        if (!strategies_.validate()) {
            if (message) {
                *message = "strategy profile contains out of range values";
            }
            return false;
        }
        if (payoff_cache_.strategy_count() != strategies_.strategy_count()) {
            if (message) {
                *message = "payoff cache strategy dimension mismatch";
            }
            return false;
        }
        if (payoff_matrix_.strategy_count != strategies_.strategy_count()) {
            if (message) {
                *message = "payoff matrix dimension mismatch";
            }
            return false;
        }
        if (sigma_.beta() <= 0.0) {
            if (message) {
                *message = "beta must be positive";
            }
            return false;
        }
        return true;
    }

    void print_summary(std::ostream& out) const {
        const auto flags = out.flags();
        const auto precision = out.precision();
        out << "Graph summary: nodes=" << graph_.node_count()
            << " edges=" << graph_.edge_count()
            << " strategies=" << strategies_.strategy_count()
            << " beta=" << sigma_.beta()
            << " active_edges=" << active_edge_count()
            << " total_rate=" << total_rate_ << '\n';
        out << "  first nodes:";
        const std::size_t preview = std::min<std::size_t>(5, graph_.node_count());
        for (std::size_t node = 0; node < preview; ++node) {
            out << ' ' << static_cast<int>(graph_.strategy(static_cast<NodeId>(node)));
        }
        out << '\n';

        out << std::fixed << std::setprecision(6)
            << "  payoff cache size: counts=" << payoff_cache_.node_count() * payoff_cache_.strategy_count()
            << " utilities=" << payoff_cache_.node_count() << '\n';
        out.flags(flags);
        out.precision(precision);
    }

    bool has_active_edges() const {
        return total_rate_ > kRateEps;
    }

    std::size_t active_edge_count() const {
        return active_edges_.size();
    }

    const std::vector<EdgeId>& active_edges() const {
        return active_edges_;
    }

    const std::vector<double>& edge_rates() const {
        return edge_rates_;
    }

    double edge_rate(EdgeId edge) const {
        if (edge >= edge_rates_.size()) {
            return 0.0;
        }
        return edge_rates_[edge];
    }

    double total_rate() const {
        return total_rate_;
    }

    static double rate_epsilon() {
        return kRateEps;
    }

    double selection_probability(EdgeId edge) const {
        if (edge >= selection_probabilities_.size()) {
            return 0.0;
        }
        return selection_probabilities_[edge];
    }

    std::uint64_t rate_refreshes() const {
        return rate_refreshes_;
    }

    std::uint64_t rate_changes() const {
        return rate_changes_;
    }

    void refresh_edge_activity(EdgeId edge, std::vector<EdgeId>* changed = nullptr) {
        if (edge >= graph_.edge_count()) {
            return;
        }

        const double old_rate = edge_rates_[edge];
        total_rate_ -= old_rate;

        const double new_rate = compute_edge_rate(edge);
        ++rate_refreshes_;
        rate_changes_ += old_rate != new_rate;
        edge_rates_[edge] = new_rate;

        if (new_rate > kRateEps) {
            add_active_edge(edge);
        } else {
            remove_active_edge(edge);
        }

        total_rate_ += new_rate;
        if (total_rate_ < 0.0) {
            total_rate_ = 0.0;
        }

        if (changed) {
            changed->push_back(edge);
        }
    }

    void on_strategy_adopted(NodeId node,
                             StrategyId old_strategy,
                             StrategyId new_strategy,
                             std::vector<EdgeId>* changed_edges = nullptr,
                             bool update_edge_rates = true) {
        if (old_strategy == new_strategy) {
            return;
        }

        if (strategy_population_.size() < strategies_.strategy_count()) {
            strategy_population_.resize(strategies_.strategy_count(), 0);
        }
        const std::size_t old_idx = static_cast<std::size_t>(old_strategy);
        const std::size_t new_idx = static_cast<std::size_t>(new_strategy);
        if (old_idx < strategy_population_.size() && strategy_population_[old_idx] > 0) {
            --strategy_population_[old_idx];
        }
        if (new_idx >= strategy_population_.size()) {
            strategy_population_.resize(new_idx + 1, 0);
        }
        ++strategy_population_[new_idx];

        auto& counts = payoff_cache_.mutable_counts();
        const auto& incoming_edges = graph_.incoming_edges(node);

        std::vector<NodeId> affected_sources;
        affected_sources.reserve(incoming_edges.size());

        for (EdgeId edge : incoming_edges) {
            const NodeId source = graph_.edge_endpoints(edge).first;
            const std::size_t old_index = payoff_cache_.flat_index(source, old_strategy);
            const std::size_t new_index = payoff_cache_.flat_index(source, new_strategy);
            if (old_index < counts.size() && counts[old_index] > 0) {
                counts[old_index] -= 1;
            }
            if (new_index < counts.size()) {
                counts[new_index] += 1;
            }
            affected_sources.push_back(source);
        }

        std::sort(affected_sources.begin(), affected_sources.end());
        affected_sources.erase(std::unique(affected_sources.begin(), affected_sources.end()), affected_sources.end());

        for (NodeId source : affected_sources) {
            recompute_node_utility(source);
        }

        recompute_node_utility(node);

        if (update_edge_rates) {
            for (NodeId source : affected_sources) {
                refresh_incident_edges(source, changed_edges);
            }
            refresh_incident_edges(node, changed_edges);
        }
    }

private:
    void recompute_node_utility(NodeId node) {
        auto& utilities = payoff_cache_.mutable_utilities();
        if (node >= utilities.size()) {
            return;
        }
        const auto& outgoing = graph_.outgoing_edges(node);

        const StrategyId self_strategy = graph_.strategy(node);
        double total = 0.0;
        for (std::size_t k = 0; k < strategies_.strategy_count(); ++k) {
            const StrategyId neighbour_strategy = static_cast<StrategyId>(k);
            const double payoff = payoff_matrix_.at(self_strategy, neighbour_strategy);
            total += payoff *
                     static_cast<double>(payoff_cache_.neighbour_count(node, neighbour_strategy));
        }
        double value = total;
        if (utility_aggregation_ == UtilityAggregation::Average) {
            value = outgoing.empty() ? 0.0 : total / static_cast<double>(outgoing.size());
        }
        utilities[node] = apply_transform(value);
    }

    void add_active_edge(EdgeId edge) {
        if (edge >= active_positions_.size()) {
            return;
        }
        if (active_positions_[edge] != kInvalidEdgePos) {
            return;
        }
        active_positions_[edge] = active_edges_.size();
        active_edges_.push_back(edge);
    }

    void remove_active_edge(EdgeId edge) {
        if (edge >= active_positions_.size()) {
            return;
        }
        const std::size_t pos = active_positions_[edge];
        if (pos == kInvalidEdgePos) {
            return;
        }
        const EdgeId last_edge = active_edges_.back();
        active_edges_[pos] = last_edge;
        active_positions_[last_edge] = pos;
        active_edges_.pop_back();
        active_positions_[edge] = kInvalidEdgePos;
    }

    void compute_selection_probabilities() {
        const std::size_t edge_count = graph_.edge_count();
        if (edge_count == 0) {
            return;
        }
        switch (selection_mode_) {
            case EdgeSelectionMode::NodeUniform: {
                const double node_prob = graph_.node_count() > 0
                                             ? 1.0 / static_cast<double>(graph_.node_count())
                                             : 0.0;
                for (NodeId node = 0; node < graph_.node_count(); ++node) {
                    const auto& outgoing = graph_.outgoing_edges(node);
                    if (outgoing.empty()) {
                        continue;
                    }
                    const double edge_prob = node_prob / static_cast<double>(outgoing.size());
                    for (EdgeId edge : outgoing) {
                        selection_probabilities_[edge] = edge_prob;
                    }
                }
                break;
            }
            case EdgeSelectionMode::EdgeUniform: {
                const double edge_prob = 1.0 / static_cast<double>(edge_count);
                std::fill(selection_probabilities_.begin(), selection_probabilities_.end(), edge_prob);
                break;
            }
            case EdgeSelectionMode::EdgeWeighted: {
                double total_weight = 0.0;
                for (double weight : graph_.edge_weights()) {
                    if (weight > 0.0) {
                        total_weight += weight;
                    }
                }
                if (total_weight <= 0.0) {
                    const double edge_prob = 1.0 / static_cast<double>(edge_count);
                    std::fill(selection_probabilities_.begin(), selection_probabilities_.end(), edge_prob);
                } else {
                    for (EdgeId edge = 0; edge < edge_count; ++edge) {
                        const double weight = graph_.edge_weight(edge);
                        selection_probabilities_[edge] = weight > 0.0 ? weight / total_weight : 0.0;
                    }
                }
                break;
            }
        }
    }

    double compute_edge_rate(EdgeId edge) const {
        if (edge >= graph_.edge_count()) {
            return 0.0;
        }
        const auto endpoints = graph_.edge_endpoints(edge);
        const StrategyId source_strategy = graph_.strategy(endpoints.first);
        const StrategyId target_strategy = graph_.strategy(endpoints.second);
        if (source_strategy == target_strategy) {
            return 0.0;
        }
        const double q = selection_probabilities_[edge];
        if (q <= 0.0) {
            return 0.0;
        }
        const double ui = payoff_cache_.utility(endpoints.first);
        const double uj = payoff_cache_.utility(endpoints.second);
        const double adoption_probability = sigma_.adoption_probability(ui, uj);
        return q * adoption_probability;
    }

    void refresh_incident_edges(NodeId node, std::vector<EdgeId>* changed) {
        const auto& outgoing = graph_.outgoing_edges(node);
        for (EdgeId edge : outgoing) {
            refresh_edge_activity(edge, changed);
        }
        const auto& incoming = graph_.incoming_edges(node);
        for (EdgeId edge : incoming) {
            refresh_edge_activity(edge, changed);
        }
    }

    void rebuild_all_rates() {
        if (edge_rates_.size() != graph_.edge_count()) {
            edge_rates_.assign(graph_.edge_count(), 0.0);
        }
        active_edges_.clear();
        active_positions_.assign(graph_.edge_count(), kInvalidEdgePos);
        total_rate_ = 0.0;
        for (EdgeId edge = 0; edge < graph_.edge_count(); ++edge) {
            const double rate = compute_edge_rate(edge);
            ++rate_refreshes_;
            rate_changes_ += edge_rates_[edge] != rate;
            edge_rates_[edge] = rate;
            if (rate > kRateEps) {
                active_positions_[edge] = active_edges_.size();
                active_edges_.push_back(edge);
                total_rate_ += rate;
            }
        }
    }

public:
    void assert_invariants() const {
        double sum = 0.0;
        for (EdgeId edge = 0; edge < edge_rates_.size(); ++edge) {
            const double rate = edge_rates_[edge];
            if (std::isnan(rate) || rate < 0.0) {
                throw std::runtime_error("edge rate invalid");
            }
            sum += rate;
            const bool active = active_positions_[edge] != kInvalidEdgePos;
            if (active && rate <= kRateEps) {
                throw std::runtime_error("active edge without positive rate");
            }
            if (!active && rate > kRateEps) {
                throw std::runtime_error("inactive edge with positive rate");
            }
        }
        if (std::abs(sum - total_rate_) > 1e-9 * (1.0 + total_rate_)) {
            throw std::runtime_error("total rate mismatch");
        }
        for (std::size_t idx = 0; idx < active_edges_.size(); ++idx) {
            const EdgeId edge = active_edges_[idx];
            if (edge >= edge_rates_.size()) {
                throw std::runtime_error("active edge index out of range");
            }
            if (active_positions_[edge] != idx) {
                throw std::runtime_error("active edge position mismatch");
            }
        }
    }

private:
    static constexpr std::size_t kInvalidEdgePos = std::numeric_limits<std::size_t>::max();
    static constexpr double kRateEps = 1e-30;
    double apply_transform(double value) const {
        if (utility_transform_ == UtilityTransform::Log1p) {
            // Push value slightly above -1 to keep log1p well-defined while preserving magnitude.
            const double min_value = -1.0 + 1e-30;
            const double clamped = value > min_value ? value : min_value;
            return std::log1p(clamped);
        }
        return value;
    }

    GraphState graph_;
    StrategySet strategies_;
    PayoffCache payoff_cache_;
    SigmaRule sigma_;
    PayoffMatrix payoff_matrix_;

    EdgeSelectionMode selection_mode_{EdgeSelectionMode::NodeUniform};
    std::vector<double> selection_probabilities_;

    std::vector<double> edge_rates_;
    std::uint64_t rate_refreshes_{0};
    std::uint64_t rate_changes_{0};
    double total_rate_{0.0};

    std::vector<EdgeId> active_edges_;
    std::vector<std::size_t> active_positions_;
    std::vector<std::size_t> strategy_population_;
    UtilityAggregation utility_aggregation_{UtilityAggregation::Average};
    UtilityTransform utility_transform_{UtilityTransform::None};
};
