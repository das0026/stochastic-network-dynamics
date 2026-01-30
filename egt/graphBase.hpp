#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "samplers/baseTypes.hpp"

// Minimal graph container: keeps adjacency lists plus per-edge weights/strategies.
class GraphState {
public:
    void reset(std::size_t node_count, const std::vector<std::pair<NodeId, NodeId>>& edge_list) {
        node_count_ = static_cast<NodeId>(node_count);
        edges_.clear();
        weights_.clear();
        strategies_.assign(node_count_, StrategyId{0});

        edges_.reserve(edge_list.size());
        weights_.resize(edge_list.size(), 0.0);

        out_edges_.assign(node_count_, {});
        in_edges_.assign(node_count_, {});

        EdgeId edge_id = 0;
        for (const auto& edge : edge_list) {
            // Store edge and update forward/backward adjacency for constant-time access.
            edges_.push_back(edge);
            if (edge.first < node_count_ && edge.second < node_count_) {
                out_edges_[edge.first].push_back(edge_id);
                in_edges_[edge.second].push_back(edge_id);
            }
            ++edge_id;
        }
    }

    std::size_t node_count() const {
        return node_count_;
    }

    std::size_t edge_count() const {
        return edges_.size();
    }

    const std::vector<EdgeId>& outgoing_edges(NodeId node) const {
        return out_edges_[node];
    }

    const std::vector<EdgeId>& incoming_edges(NodeId node) const {
        return in_edges_[node];
    }

    std::pair<NodeId, NodeId> edge_endpoints(EdgeId edge) const {
        return edges_[edge];
    }

    StrategyId strategy(NodeId node) const {
        return strategies_[node];
    }

    void set_strategy(NodeId node, StrategyId strategy) {
        strategies_[node] = strategy;
    }

    Probability edge_weight(EdgeId edge) const {
        return weights_[edge];
    }

    void set_edge_weight(EdgeId edge, Probability weight) {
        weights_[edge] = weight;
    }

    const std::vector<StrategyId>& strategies() const {
        return strategies_;
    }

    const std::vector<Probability>& edge_weights() const {
        return weights_;
    }

private:
    NodeId node_count_{0};
    std::vector<std::pair<NodeId, NodeId>> edges_;
    std::vector<Probability> weights_;
    std::vector<StrategyId> strategies_;
    std::vector<std::vector<EdgeId>> out_edges_;
    std::vector<std::vector<EdgeId>> in_edges_;
};
