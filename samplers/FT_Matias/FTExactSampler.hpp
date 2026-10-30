#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include "../samplingBaseline.hpp"

namespace ft_matias {

// Stable balanced range-tree sampler (fixed universe, no insert/delete).
// Sampling: descend by child totals, leaf uses alias for O(1) choice.
// Update: adjust leaf weight, rebuild leaf alias, propagate delta; no splitting/merging.
class FTExactSampler : public ISampler {
public:
    void build(const std::vector<Probability>& weights) override {
        counters_ = {};
        weights_ = weights;
        sanitize_weights();
        total_weight_ = std::accumulate(weights_.begin(), weights_.end(), 0.0);
        nodes_.clear();
        parent_.clear();
        leaf_of_edge_.assign(weights_.size(), kInvalid);
        offset_in_leaf_.assign(weights_.size(), 0);
        if (weights_.empty()) {
            root_ = kInvalid;
            return;
        }
        root_ = build_range(0, static_cast<EdgeId>(weights_.size()), kInvalid);
    }

    EdgeId sample() override {
        return collect_counters_ ? sample_impl<true>() : sample_impl<false>();
    }

    template <bool CollectCounters>
    EdgeId sample_impl() {
        if constexpr (CollectCounters) counters_.attempts++;
        if (root_ == kInvalid || total_weight_ <= 0.0) {
            if constexpr (CollectCounters) counters_.rejects++;
            return kInvalidEdge;
        }
        const EdgeId res = sample_node(root_, Random::uniform_close_open() * total_weight_);
        if (res == kInvalidEdge) {
            if constexpr (CollectCounters) counters_.rejects++;
        } else {
            if constexpr (CollectCounters) counters_.successes++;
        }
        return res;
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) return;
        const Probability next = sanitize(weight);
        const Probability old = weights_[edge];
        if (next == old) return;
        const Probability delta = next - old;
        weights_[edge] = next;
        total_weight_ += delta;
        const std::size_t leaf = leaf_of_edge_[edge];
        if (leaf == kInvalid) return;
        Node& ln = nodes_[leaf];
        const std::size_t pos = offset_in_leaf_[edge];
        ln.total += delta;
        ln.weights[pos] = next;
        rebuild_alias(leaf);
        // propagate
        std::size_t cur = parent_[leaf];
        while (cur != kInvalid) {
            nodes_[cur].total += delta;
            cur = parent_[cur];
        }
    }

    Probability total_weight() const override {
        return total_weight_;
    }

    SampleCounters consume_counters() {
        SampleCounters out = counters_;
        counters_ = {};
        return out;
    }

private:
    struct Node {
        EdgeId start{0}, end{0};
        Probability total{0.0};
        std::vector<std::size_t> children;
        // leaf data
        std::vector<EdgeId> indices;
        std::vector<Probability> weights;
        std::vector<double> alias_prob;
        std::vector<std::size_t> alias_idx;
        bool is_leaf() const { return children.empty(); }
    };

    static constexpr std::size_t kInvalid = std::numeric_limits<std::size_t>::max();
    static constexpr std::size_t kLeafBlock = 64;
    static constexpr std::size_t kFanout = 8;

    static Probability sanitize(Probability v) {
        if (!std::isfinite(v) || v <= 0.0) return 0.0;
        return v;
    }

    void sanitize_weights() {
        for (auto& w : weights_) w = sanitize(w);
    }

    std::size_t build_range(EdgeId l, EdgeId r, std::size_t parent_id) {
        Node node;
        node.start = l;
        node.end = r;
        const EdgeId size = r - l;
        // Reserve a slot for this node and capture its id so children can set parent correctly.
        nodes_.push_back(std::move(node));
        const std::size_t id = nodes_.size() - 1;
        parent_.push_back(parent_id);

        if (size <= static_cast<EdgeId>(kLeafBlock)) {
            Probability tot = 0.0;
            Node& leaf = nodes_[id];
            leaf.indices.reserve(size);
            leaf.weights.reserve(size);
            for (EdgeId i = l; i < r; ++i) {
                leaf.indices.push_back(i);
                leaf.weights.push_back(weights_[i]);
                tot += weights_[i];
            }
            leaf.total = tot;
            for (std::size_t off = 0; off < leaf.indices.size(); ++off) {
                leaf_of_edge_[leaf.indices[off]] = id;
                offset_in_leaf_[leaf.indices[off]] = off;
            }
            rebuild_alias(id);
            return id;
        }

        const EdgeId block = std::max<EdgeId>(1, (size + static_cast<EdgeId>(kFanout) - 1) / static_cast<EdgeId>(kFanout));
        EdgeId cur = l;
        Probability tot = 0.0;
        std::vector<std::size_t> child_ids;
        while (cur < r) {
            const EdgeId next = std::min< EdgeId >(cur + block, r);
            const std::size_t child = build_range(cur, next, id);
            child_ids.push_back(child);
            tot += nodes_[child].total;
            cur = next;
        }
        Node& inner = nodes_[id];
        inner.children = std::move(child_ids);
        inner.total = tot;
        return id;
    }

    void rebuild_alias(std::size_t node_id) {
        Node& n = nodes_[node_id];
        if (!n.is_leaf()) return;
        const std::size_t m = n.indices.size();
        n.alias_prob.assign(m, 1.0);
        n.alias_idx.resize(m);
        if (m == 0 || n.total <= 0.0) return;
        std::vector<double> scaled(m);
        std::vector<std::size_t> small, large;
        small.reserve(m); large.reserve(m);
        const double avg = static_cast<double>(n.total) / static_cast<double>(m);
        for (std::size_t i = 0; i < m; ++i) {
            scaled[i] = static_cast<double>(n.weights[i]) / avg;
            (scaled[i] < 1.0 ? small : large).push_back(i);
        }
        while (!small.empty() && !large.empty()) {
            const std::size_t s = small.back(); small.pop_back();
            const std::size_t l = large.back(); large.pop_back();
            n.alias_prob[s] = scaled[s];
            n.alias_idx[s] = l;
            scaled[l] = (scaled[l] + scaled[s]) - 1.0;
            (scaled[l] < 1.0 ? small : large).push_back(l);
        }
        for (std::size_t i : small) { n.alias_prob[i] = 1.0; n.alias_idx[i] = i; }
        for (std::size_t i : large) { n.alias_prob[i] = 1.0; n.alias_idx[i] = i; }
    }

    EdgeId sample_node(std::size_t node_id, Probability target) const {
        const Node& n = nodes_[node_id];
        if (n.is_leaf()) {
            if (n.total <= 0.0 || n.indices.empty()) return kInvalidEdge;
            const std::size_t m = n.indices.size();
            const std::size_t col = Random::uniform_index(m);
            const double coin = Random::uniform_close_open();
            if (coin < n.alias_prob[col]) return n.indices[col];
            return n.indices[n.alias_idx[col]];
        }
        Probability prefix = 0.0;
        for (std::size_t child_id : n.children) {
            const Probability w = nodes_[child_id].total;
            if (w <= 0.0) continue;
            if (target <= prefix + w) {
                return sample_node(child_id, target - prefix);
            }
            prefix += w;
        }
        return kInvalidEdge;
    }

    std::vector<Probability> weights_;
    std::vector<Node> nodes_;
    std::vector<std::size_t> parent_;
    std::vector<std::size_t> leaf_of_edge_;
    std::vector<std::size_t> offset_in_leaf_;
    Probability total_weight_{0.0};
    std::size_t root_{kInvalid};
    SampleCounters counters_{};
};

} // namespace ft_matias
