#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "baseTypes.hpp"
#include "random.hpp"

inline constexpr EdgeId kInvalidEdge = std::numeric_limits<EdgeId>::max();

struct RngAdapter {
    using IndexFn = std::size_t (*)(std::size_t);
    using RealFn = double (*)();

    RngAdapter()
        : index_fn(&Random::uniform_index), real_fn(&Random::uniform_close_open) {}

    RngAdapter(IndexFn index, RealFn real)
        : index_fn(index), real_fn(real) {}

    void set(IndexFn index, RealFn real) {
        index_fn = index;
        real_fn = real;
    }

    std::size_t index(std::size_t upper) const {
        assert(index_fn != nullptr);
        return index_fn(upper);
    }

    double unit() const {
        assert(real_fn != nullptr);
        return real_fn();
    }

private:
    IndexFn index_fn;
    RealFn real_fn;
};

class ISampler {
public:
    virtual ~ISampler() = default;

    void set_collect_counters(bool enabled) {
        collect_counters_ = enabled;
    }

    virtual void build(const std::vector<Probability>& weights) = 0;
    virtual EdgeId sample() = 0;
    virtual void update_weight(EdgeId edge, Probability weight) = 0;
    virtual Probability total_weight() const = 0;

protected:
    bool collect_counters_{true};
};

struct SampleCounters {
    std::uint64_t attempts{0};
    std::uint64_t successes{0};
    std::uint64_t rejects{0};
};

// Fenwick tree maintains prefix sums for O(log n) updates and prefix queries.
class FenwickTree {
public:
    void build(const std::vector<Probability>& weights) {
        tree_.assign(weights.size() + 1, 0.0);
        total_ = 0.0;
        for (std::size_t index = 0; index < weights.size(); ++index) {
            // Fenwick tree expects 1-based indices; push each weight individually.
            internal_update(index + 1, weights[index]);
            total_ += weights[index];
        }
    }

    void update(std::size_t zero_based_index, Probability delta) {
        if (tree_.empty()) {
            return;
        }
        // Store delta rather than new weight so callers can perform in-place adjustments.
        internal_update(zero_based_index + 1, delta);
        total_ += delta;
    }

    Probability prefix_sum(std::size_t one_based_index) const {
        Probability sum = 0.0;
        std::size_t index = one_based_index;
        while (index > 0) {
            // Accumulate tree nodes on the way to root to obtain prefix weight.
            sum += tree_[index];
            index -= least_significant_bit(index);
        }
        return sum;
    }

    EdgeId find_prefix(Probability target) const {
        if (tree_.size() <= 1) {
            return kInvalidEdge;
        }
        Probability remaining = target;
        std::size_t index = 0;
        std::size_t bit = highest_bit();
        while (bit > 0) {
            // Descend the implicit binary indexed tree to locate the bucket that
            // contains the requested prefix mass.
            const std::size_t next = index + bit;
            if (next < tree_.size() && tree_[next] <= remaining) {
                remaining -= tree_[next];
                index = next;
            }
            bit >>= 1;
        }
        std::size_t bucket = index + 1;
        if (bucket >= tree_.size()) {
            bucket = tree_.size() - 1;
        }
        return static_cast<EdgeId>(bucket - 1);
    }

    Probability total() const {
        return total_;
    }

    std::size_t size() const {
        if (tree_.empty()) {
            return 0;
        }
        return tree_.size() - 1;
    }

    void clear() {
        tree_.clear();
        total_ = 0.0;
    }

private:
    static std::size_t least_significant_bit(std::size_t value) {
        return value & (~value + 1);
    }

    void internal_update(std::size_t one_based_index, Probability delta) {
        std::size_t index = one_based_index;
        while (index < tree_.size()) {
            // Classic Fenwick update: add delta to the bucket and propagate to
            // ancestors using the least-significant-set-bit stride.
            tree_[index] += delta;
            index += least_significant_bit(index);
        }
    }

    std::size_t highest_bit() const {
        std::size_t bit = 1;
        while ((bit << 1) < tree_.size()) {
            bit <<= 1;
        }
        // `bit` ends up as the largest power-of-two less than tree_.size().
        return bit;
    }

    std::vector<Probability> tree_;
    Probability total_{0.0};
};

// Simple rejection sampler using acceptance-rejection without fallback.
class RejectionSampler : public ISampler {
public:
    void set_max_attempts(int attempts) {
        max_attempts_ = std::max(1, attempts);
    }

    void build(const std::vector<Probability>& weights) override {
        weights_ = weights;
        clamp_weights();
        refresh_statistics();
        dirty_max_ = false;
    }

    EdgeId sample() override {
        return collect_counters_ ? sample_impl<true>() : sample_impl<false>();
    }

    template <bool CollectCounters>
    EdgeId sample_impl() {
        if (weights_.empty() || total_weight_ <= 0.0) {
            return kInvalidEdge;
        }

        if (dirty_max_) {
            recompute_max();
        }

        if (max_weight_ <= kEps) {
            return kInvalidEdge;
        }

        for (int attempt = 0; attempt < max_attempts_; ++attempt) {
            if constexpr (CollectCounters) ++attempt_counters_;
            const std::size_t index = rng_.index(weights_.size());
            const EdgeId candidate = static_cast<EdgeId>(index);
            const double weight = weights_[candidate];
            if (weight <= 0.0) {
                continue;
            }
            const double acceptance = weight / max_weight_;
            const double draw = rng_.unit();
            if (draw <= acceptance) {
                if constexpr (CollectCounters) ++success_counters_;
                return candidate;
            }
        }
        if constexpr (CollectCounters) ++reject_counters_;
        return kInvalidEdge;
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) {
            return;
        }

        const double clamped = std::max<Probability>(0.0, weight);
        const double old = weights_[edge];
        const double delta = clamped - old;
        weights_[edge] = clamped;
        total_weight_ += delta;
        total_weight_ = std::max(total_weight_, 0.0);

        if (clamped >= max_weight_) {
            max_weight_ = clamped;
            dirty_max_ = false;
        } else if (std::abs(old - max_weight_) <= kEps && clamped < old) {
            dirty_max_ = true;
        }

    }

    Probability total_weight() const override {
        return total_weight_;
    }

    void set_rng(const RngAdapter& rng) {
        rng_ = rng;
    }

    SampleCounters consume_counters() {
        SampleCounters out{attempt_counters_, success_counters_, reject_counters_};
        attempt_counters_ = 0;
        success_counters_ = 0;
        reject_counters_ = 0;
        return out;
    }

private:
    static constexpr double kEps = 1e-12;

    void refresh_statistics() {
        total_weight_ = 0.0;
        max_weight_ = 0.0;
        for (double weight : weights_) {
            total_weight_ += weight;
            max_weight_ = std::max(max_weight_, weight);
        }
        total_weight_ = std::max(total_weight_, 0.0);
    }

    void clamp_weights() {
        for (double& weight : weights_) {
            if (weight < 0.0) {
                weight = 0.0;
            }
        }
    }

    void recompute_max() {
        max_weight_ = 0.0;
        for (double weight : weights_) {
            max_weight_ = std::max(max_weight_, weight);
        }
        dirty_max_ = false;
    }

    std::vector<Probability> weights_;
    Probability total_weight_{0.0};
    Probability max_weight_{0.0};
    bool dirty_max_{false};
    RngAdapter rng_{};
    int max_attempts_{1'000'000};
    std::uint64_t attempt_counters_{0};
    std::uint64_t success_counters_{0};
    std::uint64_t reject_counters_{0};
};

// Fenwick-based sampler: log-time updates and draws via prefix search.
class FenwickSampler : public ISampler {
public:
    void build(const std::vector<Probability>& weights) override {
        // Build tree fresh and keep a copy of weights for delta tracking.
        weights_ = weights;
        clamp_weights();
        tree_.build(weights_);
    }

    EdgeId sample() override {
        const Probability total = tree_.total();
        if (weights_.empty() || total <= 0.0) {
            return kInvalidEdge;
        }

        // Convert uniform(0,1) into prefix mass to binary-search in the tree.
        const double draw = rng_.unit() * total;
        return tree_.find_prefix(draw);
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) {
            return;
        }
        const Probability clamped = std::max<Probability>(0.0, weight);
        const Probability delta = clamped - weights_[edge];
        weights_[edge] = clamped;
        // Translate absolute weight to incremental delta expected by the tree structure.
        tree_.update(static_cast<std::size_t>(edge), delta);
    }

    Probability total_weight() const override {
        return tree_.total();
    }

    void set_rng(const RngAdapter& rng) {
        rng_ = rng;
    }

private:
    void clamp_weights() {
        for (double& weight : weights_) {
            if (weight < 0.0) {
                weight = 0.0;
            }
        }
    }

    std::vector<Probability> weights_;
    FenwickTree tree_;
    RngAdapter rng_{};
};
