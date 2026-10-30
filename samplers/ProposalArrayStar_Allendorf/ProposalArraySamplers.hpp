#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "../samplingBaseline.hpp"
#include "proposal-array-main/include/sampling/DynamicProposalArray.hpp"
#include "proposal-array-main/include/sampling/DynamicProposalArrayStar.hpp"

namespace proposal_array {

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

template <typename Impl>
class ProposalArraySamplerBase : public ISampler {
public:
    void build(const std::vector<Probability>& weights) override {
        const Probability total = sum_weights(weights);
        weights_ = weights;
        total_weight_ = total;
        impl_.reset();
        if (total > 0.0) {
            impl_ = std::make_unique<Impl>(weights_);
        }
        counters_ = SampleCounters{};
    }

    EdgeId sample() override {
        if (total_weight_ <= 0.0) {
            if (collect_counters_) {
                ++counters_.attempts;
                ++counters_.rejects;
            }
            return kInvalidEdge;
        }
        if (!impl_) {
            throw std::logic_error("positive Proposal Array mass has no backend");
        }
        const std::size_t index = collect_counters_ ? impl_->template sample<true>(rng_)
                                                  : impl_->template sample<false>(rng_);
        if (index >= weights_.size()) {
            throw std::runtime_error("Proposal Array failed to return a valid item index");
        }
        return static_cast<EdgeId>(index);
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) {
            throw std::out_of_range("Proposal Array update is outside the fixed item set");
        }
        check_weight(weight);
        const Probability previous = weights_[edge];
        if (previous == weight) {
            return;
        }
        const bool cancellation = previous >= total_weight_ / 2.0 && weight < previous / 2.0;
        const Probability total = cancellation || !impl_
                                      ? sum_weights(weights_, edge, weight)
                                      : (total_weight_ - previous) + weight;
        if (!std::isfinite(total)) {
            throw std::overflow_error("Proposal Array total exceeds double range");
        }
        weights_[edge] = weight;
        total_weight_ = total;
        if (total <= 0.0) {
            collect_pending_counters();
            impl_.reset();
        } else if (!impl_ || cancellation) {
            collect_pending_counters();
            impl_ = std::make_unique<Impl>(weights_);
        } else {
            impl_->update(static_cast<std::size_t>(edge), weight);
        }
    }

    Probability total_weight() const override {
        return total_weight_;
    }

    SampleCounters consume_counters() {
        collect_pending_counters();
        const SampleCounters result = counters_;
        counters_ = SampleCounters{};
        return result;
    }

protected:
    void collect_pending_counters() {
        if (impl_) {
            const auto inner = impl_->consume_counters();
            counters_.attempts += inner.attempts;
            counters_.rejects += inner.rejects;
            counters_.successes += inner.successes;
        }
    }

    static void check_weight(Probability weight) {
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument("Proposal Array weights must be finite and nonnegative");
        }
    }

    static Probability sum_weights(const std::vector<Probability>& weights,
                                   EdgeId replacement = kInvalidEdge, Probability next = 0.0) {
        Probability sum = 0.0;
        Probability correction = 0.0;
        for (std::size_t index = 0; index < weights.size(); ++index) {
            const Probability weight = index == replacement ? next : weights[index];
            check_weight(weight);
            const Probability updated = sum + weight;
            correction += sum >= weight ? (sum - updated) + weight : (weight - updated) + sum;
            sum = updated;
        }
        const Probability total = sum + correction;
        if (!std::isfinite(total)) {
            throw std::overflow_error("Proposal Array total exceeds double range");
        }
        return total;
    }

    std::vector<Probability> weights_;
    Probability total_weight_{0.0};
    std::unique_ptr<Impl> impl_;
    SfmtGenerator rng_;
    SampleCounters counters_;
};

class ProposalArraySampler : public ProposalArraySamplerBase<sampling::DynamicProposalArray> {};

class ProposalArrayStarSampler : public ProposalArraySamplerBase<sampling::DynamicProposalArrayStar> {};

}
