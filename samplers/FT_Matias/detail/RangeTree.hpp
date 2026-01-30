#pragma once

#include <algorithm>
#include <vector>
#include "WeightUtils.hpp"

namespace ft_matias::detail {

struct RangeNode {
    std::size_t level{0};
    std::size_t start{0};
    std::size_t end{0}; // exclusive
    double total{0.0};
    std::vector<std::size_t> children; // indices into nodes vector
    // Leaf elements (only set on bottom level)
    std::vector<std::size_t> indices;
    std::vector<double> weights;
    std::vector<double> alias_prob;
    std::vector<std::size_t> alias_idx;
};

struct RangeTree {
    std::vector<RangeNode> nodes;
    std::size_t root{std::numeric_limits<std::size_t>::max()};
};

// Build a balanced range tree with fixed fanout, storing totals and alias for leaves.
inline RangeTree build_tree(const std::vector<double>& weights,
                            std::size_t fanout = 8,
                            std::size_t leaf_block = 16) {
    RangeTree tree;
    const std::size_t n = weights.size();
    std::function<std::size_t(std::size_t, std::size_t, std::size_t)> build =
        [&](std::size_t l, std::size_t r, std::size_t level) -> std::size_t {
            RangeNode node;
            node.level = level;
            node.start = l;
            node.end = r;
            const std::size_t size = r - l;
            if (size <= leaf_block) {
                node.indices.reserve(size);
                node.weights.reserve(size);
                double tot = 0.0;
                for (std::size_t i = l; i < r; ++i) {
                    node.indices.push_back(i);
                    node.weights.push_back(weights[i]);
                    tot += weights[i];
                }
                node.total = tot;
                tree.nodes.push_back(std::move(node));
                return tree.nodes.size() - 1;
            }
            const std::size_t block = std::max<std::size_t>(1, (size + fanout - 1) / fanout);
            std::size_t cur = l;
            double tot = 0.0;
            while (cur < r) {
                const std::size_t next = std::min<std::size_t>(cur + block, r);
                const std::size_t child = build(cur, next, level + 1);
                node.children.push_back(child);
                tot += tree.nodes[child].total;
                cur = next;
            }
            node.total = tot;
            tree.nodes.push_back(std::move(node));
            return tree.nodes.size() - 1;
        };
    tree.root = build(0, n, 0);
    return tree;
}

} // namespace ft_matias::detail
