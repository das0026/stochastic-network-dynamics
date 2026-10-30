#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

#include "../samplingBaseline.hpp"

namespace ft_matias {

// Range-tree sampler inspired by Matias–Vitter–Ni (fixed universe, no insert/delete).
// - Build a balanced k-ary tree over contiguous index ranges.
// - Sampling: descend by cumulative child weights (O(log_fanout N)).
// - Update: adjust leaf weight and propagate delta to ancestors (O(log_fanout N)).
class FTSampler : public ISampler {
public:
    void build(const std::vector<Probability>& weights) override {
        weights_ = weights;
        sanitize_weights();
        nodes_.clear();
        total_weight_ = std::accumulate(weights_.begin(), weights_.end(), 0.0);
        if (weights_.empty()) {
            root_ = kInvalidNode;
            return;
        }
        root_ = build_range(0, static_cast<EdgeId>(weights_.size()));
        counters_ = SampleCounters{};
    }

    EdgeId sample() override {
        return collect_counters_ ? sample_impl<true>() : sample_impl<false>();
    }

    template <bool CollectCounters>
    EdgeId sample_impl() {
        if (root_ == kInvalidNode || total_weight_ <= 0.0) {
            return kInvalidEdge;
        }
        if constexpr (CollectCounters) ++counters_.attempts;
        const double target = Random::uniform_close_open() * total_weight_;
        const EdgeId result = sample_node(root_, target);
        if (result != kInvalidEdge) {
            if constexpr (CollectCounters) ++counters_.successes;
        } else {
            if constexpr (CollectCounters) ++counters_.rejects;
        }
        return result;
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) return;
        const Probability next = sanitize(weight);
        if (next == weights_[edge]) return;
        const Probability delta = next - weights_[edge];
        weights_[edge] = next;
        total_weight_ += delta;
        update_node(root_, edge, delta);
    }

    Probability total_weight() const override {
        return total_weight_;
    }

    SampleCounters consume_counters() {
        SampleCounters out = counters_;
        counters_ = SampleCounters{};
        return out;
    }

private:
    struct Node {
        EdgeId start{0};
        EdgeId end{0}; // exclusive
        Probability total{0.0};
        std::vector<EdgeId> children;
    };

    static constexpr EdgeId kInvalidNode = std::numeric_limits<EdgeId>::max();
    static constexpr int kFanout = 8;
    static constexpr int kLeafBlock = 16;

    static Probability sanitize(Probability v) {
        if (!std::isfinite(v) || v <= 0.0) return 0.0;
        return v;
    }

    void sanitize_weights() {
        for (auto& w : weights_) {
            w = sanitize(w);
        }
    }

    EdgeId build_range(EdgeId l, EdgeId r) {
        Node node;
        node.start = l;
        node.end = r;
        const EdgeId size = r - l;
        if (size <= kLeafBlock) {
            Probability subtotal = 0.0;
            for (EdgeId i = l; i < r; ++i) subtotal += weights_[i];
            node.total = subtotal;
            nodes_.push_back(node);
            return static_cast<EdgeId>(nodes_.size() - 1);
        }
        const EdgeId child_size = std::max<EdgeId>(1, (size + kFanout - 1) / kFanout);
        EdgeId cur = l;
        while (cur < r) {
            const EdgeId next = std::min< EdgeId >(cur + child_size, r);
            EdgeId child_id = build_range(cur, next);
            node.children.push_back(child_id);
            node.total += nodes_[child_id].total;
            cur = next;
        }
        nodes_.push_back(node);
        return static_cast<EdgeId>(nodes_.size() - 1);
    }

    EdgeId sample_node(EdgeId node_id, Probability target) const {
        const Node& node = nodes_[node_id];
        if (node.children.empty()) {
            Probability prefix = 0.0;
            for (EdgeId i = node.start; i < node.end; ++i) {
                prefix += weights_[i];
                if (target <= prefix) return i;
            }
            return node.end - 1;
        }
        Probability prefix = 0.0;
        for (EdgeId child_id : node.children) {
            const Probability w = nodes_[child_id].total;
            if (w <= 0.0) continue;
            if (target <= prefix + w) {
                return sample_node(child_id, target - prefix);
            }
            prefix += w;
        }
        return kInvalidEdge;
    }

    bool update_node(EdgeId node_id, EdgeId index, Probability delta) {
        Node& node = nodes_[node_id];
        if (index < node.start || index >= node.end) return false;
        node.total += delta;
        if (node.children.empty()) return true;
        for (EdgeId child_id : node.children) {
            if (update_node(child_id, index, delta)) return true;
        }
        return true;
    }

    std::vector<Probability> weights_;
    std::vector<Node> nodes_;
    EdgeId root_{kInvalidNode};
    Probability total_weight_{0.0};
    SampleCounters counters_;
};

} // namespace ft_matias
