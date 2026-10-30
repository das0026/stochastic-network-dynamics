#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "samplers/baseTypes.hpp"

namespace voter {

inline constexpr const char* kBatchRule = "sampled_multiset_uniform_target_v1";
inline constexpr const char* kBatchSamplingTiming = "candidate_batch_including_selection_v1";
inline constexpr const char* kStagedBatchSamplingTiming = "candidate_edge_collection_only_v1";
inline constexpr const char* kPerDrawSamplingTiming = "sampler_calls_only_v1";

inline const char* sampling_timing_scope(bool per_draw, bool staged) {
    return per_draw ? kPerDrawSamplingTiming : (staged ? kStagedBatchSamplingTiming : kBatchSamplingTiming);
}

class OpinionBatch {
public:
    OpinionBatch(std::size_t node_count, std::size_t sample_count)
        : candidate_counts_(node_count, 0), selected_opinions_(node_count, StrategyId{0}) {
        targets_.reserve(std::min(node_count, sample_count));
    }

    void clear() {
        for (NodeId target : targets_) {
            candidate_counts_[target] = 0;
        }
        targets_.clear();
    }

    template <typename DrawIndex>
    void add(NodeId target, StrategyId opinion, DrawIndex draw_index) {
        if (target >= candidate_counts_.size()) {
            throw std::out_of_range("Voter batch target exceeds the node count");
        }
        const std::size_t count = ++candidate_counts_[target];
        if (count == 1) {
            targets_.push_back(target);
            selected_opinions_[target] = opinion;
        } else if (draw_index(count) == 0) {
            selected_opinions_[target] = opinion;
        }
    }

    std::size_t size() const {
        return targets_.size();
    }

    void apply(std::vector<StrategyId>& opinions, std::vector<std::size_t>& histogram) const {
        if (opinions.size() != candidate_counts_.size()) {
            throw std::invalid_argument("Voter batch opinion vector has the wrong size");
        }
        for (NodeId target : targets_) {
            const StrategyId previous = opinions[target];
            const StrategyId selected = selected_opinions_[target];
            if (previous != selected) {
                if (previous < histogram.size() && histogram[previous] > 0) {
                    --histogram[previous];
                }
                if (selected >= histogram.size()) {
                    histogram.resize(static_cast<std::size_t>(selected) + 1, 0);
                }
                ++histogram[selected];
            }
            opinions[target] = selected;
        }
    }

private:
    std::vector<std::size_t> candidate_counts_;
    std::vector<StrategyId> selected_opinions_;
    std::vector<NodeId> targets_;
};

}
