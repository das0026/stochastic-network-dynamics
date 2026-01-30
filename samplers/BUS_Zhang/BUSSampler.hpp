#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "../samplingBaseline.hpp"
#include "WSS-WIRS-main/WSSWIRS/basic_alias.hpp"
#include "WSS-WIRS-main/WSSWIRS/QuickBucket.hpp"

namespace bus_zhang {

// Thin adapter around QuickBucket (original BUS code) to ISampler.
// Fixed universe: weights_ size defines number of items. Weight 0 means absent.
class BucketSampler : public ISampler {
public:
    using Counters = SampleCounters;
    static constexpr std::uint64_t kRejectMinAttempts = 10000;
    static constexpr double kRejectRatioThreshold = 0.9999;

    void build(const std::vector<Probability>& weights) override {
        weights_ = weights;
        std::for_each(weights_.begin(), weights_.end(), [](Probability& w) { w = sanitize(w); });
        elements_.clear();
        elements_.reserve(weights_.size());
        counters_ = SampleCounters{};
        for (std::size_t i = 0; i < weights_.size(); ++i) {
            const double w = weights_[i];
            if (w > 0.0) {
                elements_.push_back(Element(static_cast<int>(i), static_cast<int>(i), static_cast<float>(w)));
            }
        }
        raw_total_weight_ = std::accumulate(weights_.begin(), weights_.end(), 0.0);
        if (!std::isfinite(raw_total_weight_) || raw_total_weight_ <= 0.0 || elements_.empty()) {
            bucket_.reset();
            total_weight_ = 0.0;
            return;
        }
        bucket_ = std::make_unique<BucketMethod>(static_cast<int>(elements_.size()), elements_);
        // Align BUS RNG with the global Random seed so different backends draw
        // from the same source instead of the hard-coded 777 in QuickBucket.
        bucket_->rng = decltype(bucket_->rng)(Random::uniform_uint64());
        total_weight_ = bucket_ ? bucket_->tot_weight : 0.0;
    }

    EdgeId sample() override {
        if (too_many_rejects()) {
            ++counters_.attempts;
            ++counters_.rejects;
            return kInvalidEdge;
        }
        if (!std::isfinite(raw_total_weight_) || raw_total_weight_ <= 0.0 || !bucket_ || bucket_->tot_weight <= 0.0) {
            ++counters_.attempts;
            ++counters_.rejects;
            return kInvalidEdge;
        }
        const int val = bucket_->random_sample_value();
        if (bucket_) {
            auto inner = bucket_->consume_counters();
            counters_.attempts += inner.attempts;
            counters_.rejects += inner.rejects;
            counters_.successes += inner.successes;
        }
        if (too_many_rejects()) {
            ++counters_.rejects;
            return kInvalidEdge;
        }
        if (val >= 0) {
            return static_cast<EdgeId>(val);
        }
        ++counters_.rejects;
        return kInvalidEdge;
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) return;
        const double next = sanitize(weight);
        const double old = weights_[edge];
        weights_[edge] = next;
        raw_total_weight_ += next - old;
        if (!std::isfinite(raw_total_weight_) || raw_total_weight_ <= 0.0) {
            bucket_.reset();
            total_weight_ = 0.0;
            return;
        }
        if (!bucket_) {
            build(weights_);
            return;
        }
        if (old > 0.0 && next <= 0.0) {
            bucket_->delete_element(static_cast<int>(edge));
        } else if (old <= 0.0 && next > 0.0) {
            Element e(static_cast<int>(edge), static_cast<int>(edge), static_cast<float>(next));
            bucket_->insert_element(e);
        } else if (next > 0.0) {
            bucket_->update_weight(static_cast<int>(edge), static_cast<double>(next));
        }
        total_weight_ = bucket_->tot_weight;
    }

    Probability total_weight() const override {
        return raw_total_weight_;
    }

    SampleCounters consume_counters() {
        SampleCounters out = counters_;
        counters_ = SampleCounters{};
        return out;
    }

private:
    static double sanitize(double w) {
        if (!std::isfinite(w) || w <= 0.0) return 0.0;
        return w;
    }

    bool too_many_rejects() const {
        if (counters_.attempts < kRejectMinAttempts) {
            return false;
        }
        const double ratio = static_cast<double>(counters_.rejects) /
                             static_cast<double>(counters_.attempts);
        return ratio >= kRejectRatioThreshold;
    }

    std::vector<Probability> weights_;
    std::vector<Element> elements_;
    std::unique_ptr<BucketMethod> bucket_;
    double total_weight_{0.0};
    double raw_total_weight_{0.0};
    SampleCounters counters_;
};

} // namespace bus_zhang
