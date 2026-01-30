#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

#include "../samplingBaseline.hpp"
#include "proposal-array-main/include/sampling/DynamicProposalArray.hpp"
#include "proposal-array-main/include/sampling/DynamicProposalArrayStar.hpp"

namespace proposal_array {

// Adapter that exposes Random::uniform_uint64() as a UniformRandomBitGenerator
// so std::uniform_* distributions inside the Proposal Array code can reuse our
// existing RNG stream.
class SfmtGenerator {
public:
    using result_type = std::uint64_t;

    static constexpr result_type min() {
        return std::numeric_limits<result_type>::min();
    }

    static constexpr result_type max() {
        return std::numeric_limits<result_type>::max();
    }

    result_type operator()() {
        return Random::uniform_uint64();
    }
};

inline Probability sanitize_weight(Probability value) {
    if (!std::isfinite(value) || value <= 0.0) {
        return 0.0;
    }
    return value;
}

template <typename Impl>
class ProposalArraySamplerBase : public ISampler {
public:
    static constexpr Probability kStarFloor = 1e-12;
    static constexpr Probability kStarMaxRatio = 1e6;
    static constexpr std::uint64_t kRejectMinAttempts = 10000;
    static constexpr double kRejectRatioThreshold = 0.9999;

    void build(const std::vector<Probability>& weights) override {
        raw_weights_ = weights;
        std::for_each(raw_weights_.begin(), raw_weights_.end(), [](Probability& w) { w = sanitize_weight(w); });
        raw_total_weight_ = std::accumulate(raw_weights_.begin(), raw_weights_.end(), 0.0);
        if (!std::isfinite(raw_total_weight_) || raw_total_weight_ <= 0.0) {
            weights_.clear();
            impl_.reset();
            fallback_.reset();
            use_fallback_ = false;
            total_weight_ = 0.0;
            counters_ = SampleCounters{};
            return;
        }
        weights_ = raw_weights_;
        use_fallback_ = false;
        fallback_.reset();
        if constexpr (std::is_same_v<Impl, sampling::DynamicProposalArrayStar>) {
            std::size_t zero_count = 0;
            for (Probability w : raw_weights_) {
                if (w <= 0.0) {
                    ++zero_count;
                }
            }
            if (zero_count > 0) {
                use_fallback_ = true;
            }
        }
        if constexpr (std::is_same_v<Impl, sampling::DynamicProposalArrayStar>) {
            if (!use_fallback_) {
                for (auto& w : weights_) {
                    if (w < kStarFloor) {
                        w = kStarFloor;
                    }
                }
                total_weight_ = std::accumulate(weights_.begin(), weights_.end(), 0.0);
                const double avg = total_weight_ / static_cast<double>(weights_.size());
                if (std::isfinite(avg) && avg > 0.0) {
                    const double cap = avg * kStarMaxRatio;
                    for (auto& w : weights_) {
                        if (w > cap) {
                            w = cap;
                        }
                    }
                }
            }
        }
        if (use_fallback_) {
            total_weight_ = raw_total_weight_;
        } else {
            total_weight_ = std::accumulate(weights_.begin(), weights_.end(), 0.0);
        }
        if (weights_.empty()) {
            impl_.reset();
            return;
        }
        if constexpr (std::is_same_v<Impl, sampling::DynamicProposalArrayStar>) {
            if (use_fallback_) {
                fallback_ = std::make_unique<sampling::DynamicProposalArray>(raw_weights_);
                impl_.reset();
                counters_ = SampleCounters{};
                return;
            }
            if (!safe_average()) {
                impl_.reset();
                return;
            }
        }
        impl_ = std::make_unique<Impl>(weights_);
        counters_ = SampleCounters{};
    }

    EdgeId sample() override {
        if (too_many_rejects()) {
            ++counters_.attempts;
            ++counters_.rejects;
            return kInvalidEdge;
        }
        if (!std::isfinite(raw_total_weight_) || raw_total_weight_ <= 0.0) {
            ++counters_.attempts;
            ++counters_.rejects;
            return kInvalidEdge;
        }
        if (use_fallback_ && fallback_) {
            const std::size_t index = fallback_->sample(rng_);
            auto inner = fallback_->consume_counters();
            counters_.attempts += inner.attempts;
            counters_.rejects += inner.rejects;
            counters_.successes += inner.successes;
            if (too_many_rejects()) {
                ++counters_.rejects;
                return kInvalidEdge;
            }
            if (index >= weights_.size()) {
                ++counters_.rejects;
                return kInvalidEdge;
            }
            return static_cast<EdgeId>(index);
        }
        if (!impl_ || total_weight_ <= 0.0) {
            ++counters_.attempts;
            ++counters_.rejects;
            return kInvalidEdge;
        }
        const std::size_t index = impl_->sample(rng_);
        if (impl_) {
            auto inner = impl_->consume_counters();
            counters_.attempts += inner.attempts;
            counters_.rejects += inner.rejects;
            counters_.successes += inner.successes;
        }
        if (too_many_rejects()) {
            ++counters_.rejects;
            return kInvalidEdge;
        }
        if (index >= weights_.size()) {
            ++counters_.rejects;
            return kInvalidEdge;
        }
        return static_cast<EdgeId>(index);
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) {
            return;
        }
        Probability raw_next = sanitize_weight(weight);
        raw_total_weight_ += raw_next - raw_weights_[edge];
        raw_weights_[edge] = raw_next;
        if (!std::isfinite(raw_total_weight_) || raw_total_weight_ <= 0.0) {
            impl_.reset();
            fallback_.reset();
            use_fallback_ = false;
            total_weight_ = 0.0;
            return;
        }
        Probability next = raw_next;
        if (use_fallback_ && fallback_) {
            weights_[edge] = raw_next;
            total_weight_ = raw_total_weight_;
            fallback_->update(static_cast<std::size_t>(edge), raw_next);
            return;
        }
        if constexpr (std::is_same_v<Impl, sampling::DynamicProposalArrayStar>) {
            if (raw_next <= 0.0) {
                use_fallback_ = true;
                fallback_ = std::make_unique<sampling::DynamicProposalArray>(raw_weights_);
                impl_.reset();
                weights_[edge] = raw_next;
                total_weight_ = raw_total_weight_;
                return;
            }
            if (next < kStarFloor) {
                next = kStarFloor;
            }
            const double avg = (total_weight_ - weights_[edge] + next) / static_cast<double>(weights_.size());
            if (std::isfinite(avg) && avg > 0.0) {
                const double cap = avg * kStarMaxRatio;
                if (next > cap) {
                    next = cap;
                }
            }
        }
        total_weight_ += next - weights_[edge];
        weights_[edge] = next;
        if constexpr (std::is_same_v<Impl, sampling::DynamicProposalArrayStar>) {
            if (!safe_average()) {
                impl_.reset();
                return;
            }
            if (!impl_) {
                impl_ = std::make_unique<Impl>(weights_);
                return;
            }
        } else if (!impl_) {
            return;
        }
        impl_->update(static_cast<std::size_t>(edge), next);
    }

    Probability total_weight() const override {
        return raw_total_weight_;
    }

    SampleCounters consume_counters() {
        SampleCounters out = counters_;
        counters_ = SampleCounters{};
        return out;
    }

protected:
    bool too_many_rejects() const {
        if (counters_.attempts < kRejectMinAttempts) {
            return false;
        }
        const double ratio = static_cast<double>(counters_.rejects) /
                             static_cast<double>(counters_.attempts);
        return ratio >= kRejectRatioThreshold;
    }

    bool safe_average() const {
        if (weights_.empty()) {
            return false;
        }
        if (!std::isfinite(total_weight_) || total_weight_ <= 0.0) {
            return false;
        }
        const double avg = total_weight_ / static_cast<double>(weights_.size());
        return std::isfinite(avg) && avg > 0.0;
    }

    std::vector<Probability> weights_;
    std::vector<Probability> raw_weights_;
    Probability total_weight_{0.0};
    Probability raw_total_weight_{0.0};
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<sampling::DynamicProposalArray> fallback_;
    bool use_fallback_{false};
    SfmtGenerator rng_;
    SampleCounters counters_;
};

class ProposalArraySampler : public ProposalArraySamplerBase<sampling::DynamicProposalArray> {};

class ProposalArrayStarSampler : public ProposalArraySamplerBase<sampling::DynamicProposalArrayStar> {};

} // namespace proposal_array
