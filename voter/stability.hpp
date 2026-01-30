#pragma once

#include <cstddef>
#include <deque>
#include <utility>
#include <vector>

// Tracks per-strategy min/max within a sliding window to detect stability.
class StrategyStabilityTracker {
public:
    StrategyStabilityTracker(std::size_t window, double delta, std::size_t strategy_count, std::size_t node_count)
        : window_(window),
          delta_(delta >= 0.0 ? delta : 0.0),
          node_count_(node_count),
          min_queues_(strategy_count),
          max_queues_(strategy_count) {}

    bool enabled() const {
        return window_ > 0 && node_count_ > 0 && !min_queues_.empty();
    }

    bool push(const std::vector<std::size_t>& histogram) {
        if (!enabled()) {
            return false;
        }
        const std::size_t index = cursor_;
        for (std::size_t strat = 0; strat < min_queues_.size(); ++strat) {
            const double share = (strat < histogram.size())
                                     ? static_cast<double>(histogram[strat]) / static_cast<double>(node_count_)
                                     : 0.0;
            auto& minq = min_queues_[strat];
            while (!minq.empty() && minq.back().second >= share) {
                minq.pop_back();
            }
            minq.emplace_back(index, share);

            auto& maxq = max_queues_[strat];
            while (!maxq.empty() && maxq.back().second <= share) {
                maxq.pop_back();
            }
            maxq.emplace_back(index, share);
        }

        ++cursor_;
        const std::size_t threshold = (cursor_ > window_) ? cursor_ - window_ : 0;
        for (std::size_t strat = 0; strat < min_queues_.size(); ++strat) {
            auto& minq = min_queues_[strat];
            while (!minq.empty() && minq.front().first < threshold) {
                minq.pop_front();
            }
            auto& maxq = max_queues_[strat];
            while (!maxq.empty() && maxq.front().first < threshold) {
                maxq.pop_front();
            }
        }

        if (filled_ < window_) {
            ++filled_;
            return false;
        }
        for (std::size_t strat = 0; strat < min_queues_.size(); ++strat) {
            const double min_val = min_queues_[strat].empty() ? 0.0 : min_queues_[strat].front().second;
            const double max_val = max_queues_[strat].empty() ? 0.0 : max_queues_[strat].front().second;
            if ((max_val - min_val) > delta_) {
                return false;
            }
        }
        return true;
    }

private:
    std::size_t window_{0};
    double delta_{0.0};
    std::size_t node_count_{0};
    std::size_t cursor_{0};
    std::size_t filled_{0};
    std::vector<std::deque<std::pair<std::size_t, double>>> min_queues_;
    std::vector<std::deque<std::pair<std::size_t, double>>> max_queues_;
};
