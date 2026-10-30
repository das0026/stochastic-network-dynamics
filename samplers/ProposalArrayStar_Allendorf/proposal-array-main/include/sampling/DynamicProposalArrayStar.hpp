#pragma once
#include <cassert>
#include <functional>
#include <queue>
#include <random>
#include <vector>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <limits>
#include <stdexcept>
#include <string>

namespace sampling {

class DynamicProposalArrayStar {
public:
    struct Counters {
        std::uint64_t attempts{0};
        std::uint64_t rejects{0};
        std::uint64_t successes{0};
    };

    static constexpr std::uint64_t kMaxRetry = 1000000;

    DynamicProposalArrayStar(const std::vector<double>& weights) :
        weights_(weights), R_(weights.size()), real_dist_(0, 1) {
        N_ = weights.size();
        P1_.reserve(2 * N_);
        P2_.reserve(2 * N_);
        reconstruct();
    }

    template <bool CollectCounters = true, typename Generator>
    size_t sample(Generator&& gen) {
        if (N_ == 0 || !std::isfinite(W_) || W_ <= 0.0 || !std::isfinite(avg_) || avg_ <= 0.0) {
            if constexpr (CollectCounters) ++counters_.attempts;
            if constexpr (CollectCounters) ++counters_.rejects;
            return N_;
        }
        auto& P_cur = cur_ ? P1_ : P2_;
        auto& P_nxt = cur_ ? P2_ : P1_;
        const size_t migrated = s_ > 0 ? static_cast<size_t>(s_) : 0;
        size_t buckets;
        if (s_ >= 0) buckets = R_.size() + migrated + P_cur.size() + 2 * P_nxt.size();
        else buckets = 2 * R_.size() + 2 * P_cur.size() + P_nxt.size();
        std::uniform_int_distribution<size_t> entry_dist(0, buckets - 1);
        for (std::uint64_t tries = 0; tries < kMaxRetry; ++tries) {
            if constexpr (CollectCounters) ++counters_.attempts;
            const size_t slot = entry_dist(gen);
            const size_t index = s_ >= 0 ? (slot < 2 * migrated ? slot / 2 : slot - migrated) : slot / 2;
            if (index < R_.size()) {
                double p_acc = R_[index];
                if (s_ < 0 && index < static_cast<size_t>(-s_)) {
                    p_acc /= 2;
                }
                if (real_dist_(gen) < p_acc) {
                    if constexpr (CollectCounters) ++counters_.successes;
                    return index;
                } else {
                    if constexpr (CollectCounters) ++counters_.rejects;
                }
            } else {
                if constexpr (CollectCounters) ++counters_.successes;
                if (s_ >= 0) {
                    if (index < R_.size() + P_cur.size()) {
                        return P_cur[index - R_.size()].first;
                    } else {
                        return P_nxt[(index - R_.size() - P_cur.size()) / 2].first;
                    }
                } else {
                    if (index < R_.size() + P_cur.size()) {
                        return P_cur[index - R_.size()].first;
                    } else {
                        return P_nxt[slot - 2 * (R_.size() + P_cur.size())].first;
                    }
                }
            }
        }
        return N_;
    }

    void update(size_t i, double w) {
        if (i >= N_) {
            throw std::out_of_range("PA* update is outside the item set");
        }
        if (!std::isfinite(w) || w < 0.0) {
            throw std::invalid_argument("PA* weights must be finite and nonnegative");
        }
        double w_old = weights_[i];
        const bool cancellation = w_old >= W_ / 2.0 && w < w_old / 2.0;
        W_ = (W_ - w_old) + w;
        weights_[i] = w;

        if (cancellation || !std::isfinite(W_) || W_ <= 0.0 || avg_ <= 0.0) {
            reconstruct();
            return;
        }

        const double avg_now = (N_ > 0) ? (W_ / static_cast<double>(N_)) : 0.0;
        const double scale_change = avg_now / avg_;
        if (!std::isfinite(scale_change) || scale_change > 2.0 || scale_change < 0.5
                || (avg_ > std::numeric_limits<double>::max() / 2.0 && avg_now > avg_)) {
            reconstruct();
            return;
        }
        if (!std::isfinite(avg_now) || avg_now <= 0.0) {
            avg_ = avg_now;
            prev_avg_ = avg_now;
            s_ = 0;
            cur_ = true;
            P1_.clear();
            P2_.clear();
            L_.assign(N_, std::vector<size_t>());
            std::fill(R_.begin(), R_.end(), 0.0);
            return;
        }
        if (!std::isfinite(prev_avg_) || prev_avg_ <= 0.0) {
            avg_ = avg_now;
            prev_avg_ = avg_now;
            s_ = 0;
            cur_ = true;
            P1_.clear();
            P2_.clear();
            construct();
            return;
        }

        double avg_power = (s_ > 0 && i < s_) ? avg_ * 2 : (s_ < 0 && i < -s_) ? avg_ / 2 : avg_;
        bool d = (s_ > 0 && i < s_) || (s_ < 0 && i < -s_);
        if (w > w_old) {
            size_t count = std::floor(scaled_weight(w, avg_power));
            size_t old_count = L_[i].size();
            for (size_t c = old_count; c < count; ++c) {
                insert(i, !d);
            }
            R_[i] = scaled_weight(w, avg_power) - count;
        } else if (w < w_old) {
            size_t count = std::floor(scaled_weight(w, avg_power));
            size_t old_count = L_[i].size();
            for (size_t c = old_count; c > count; --c) {
                erase(i, !d);
            }
            R_[i] = scaled_weight(w, avg_power) - count;
        }

        const double ratio = avg_now / prev_avg_;
        int64_t steps = 0;
        if (std::isfinite(ratio) && ratio > 0.0) {
            steps = static_cast<int64_t>(3 * static_cast<double>(N_) * std::log2(ratio));
            if (avg_now > prev_avg_) steps++;
            if (avg_now < prev_avg_) steps--;
        }
        prev_avg_ = avg_now;

        while (steps > 0 && s_ < static_cast<int64_t>(N_)) {
            bool d = s_ < 0;
            int64_t j = d ? -s_ - 1 : s_;
            double next_power = d ? avg_ : avg_ * 2;
            double weight = weights_[j];
            size_t count = std::floor(scaled_weight(weight, next_power));
            size_t old_count = L_[j].size();
            for (size_t c = 0; c < old_count; ++c) {
                erase(j, !d);
                if (steps > 0) steps--;
            }
            for (size_t c = 0; c < count; ++c) {
                insert(j, d);
                if (steps > 0) steps--;
            }
            R_[j] = scaled_weight(weight, next_power) - count;
            s_++;
        }
        if (s_ >= static_cast<int64_t>(N_) && W_ / N_ > 2 * avg_) {
            avg_ *= 2;
            s_ = 0;
            cur_ = !cur_;
        }
        while (steps < 0 && -s_ < static_cast<int64_t>(N_)) {
            bool d = s_ > 0;
            int64_t j = d ? s_ - 1 : -s_;
            double next_power = d ? avg_ : avg_ / 2;
            double weight = weights_[j];
            size_t count = std::floor(scaled_weight(weight, next_power));
            size_t old_count = L_[j].size();
            for (size_t c = 0; c < old_count; ++c) {
                erase(j, !d);
                if (steps < 0) steps++;
            }
            for (size_t c = 0; c < count; ++c) {
                insert(j, d);
                if (steps < 0) steps++;
            }
            R_[j] = scaled_weight(weight, next_power) - count;
            s_--;
        }
        if (-s_ >= static_cast<int64_t>(N_) && W_ / N_ < avg_ / 2) {
            avg_ /= 2;
            s_ = 0;
            cur_ = !cur_;
        }
    }

    size_t push(double w) {
        size_t i = weights_.size();
        weights_.push_back(0.0);
        R_.push_back(0.0);
        L_.push_back(std::vector<size_t>());
        N_++;
        update(i, w);
        return i;
    }

    Counters consume_counters() {
        Counters out = counters_;
        counters_ = Counters{};
        return out;
    }

    bool validate(std::string* message = nullptr) const {
        const auto fail = [message](const std::string& reason) {
            if (message) *message = reason;
            return false;
        };
        if (weights_.size() != N_ || R_.size() != N_ || L_.size() != N_
                || s_ > static_cast<int64_t>(N_) || s_ < -static_cast<int64_t>(N_)) {
            return fail("PA* vector or migration bounds differ");
        }
        long double total = 0.0L;
        for (std::size_t item = 0; item < N_; ++item) {
            const bool migrated = (s_ > 0 && item < static_cast<std::size_t>(s_))
                                  || (s_ < 0 && item < static_cast<std::size_t>(-s_));
            const double power = migrated ? (s_ > 0 ? avg_ * 2.0 : avg_ / 2.0) : avg_;
            const long double represented = (static_cast<long double>(L_[item].size()) + R_[item]) * power;
            if (!std::isfinite(R_[item]) || R_[item] < 0.0 || R_[item] > 1.0
                    || std::abs(represented - weights_[item]) > 1e-12L * weights_[item]) {
                return fail("PA* item mass differs from input");
            }
            const auto& pool = (cur_ != migrated) ? P1_ : P2_;
            for (std::size_t link = 0; link < L_[item].size(); ++link) {
                const std::size_t position = L_[item][link];
                if (position >= pool.size() || pool[position].first != item || pool[position].second != link) {
                    return fail("PA* item-to-proposal link differs");
                }
            }
            total += weights_[item];
        }
        for (const auto* pool : {&P1_, &P2_}) {
            for (std::size_t position = 0; position < pool->size(); ++position) {
                const auto entry = (*pool)[position];
                if (entry.first >= N_ || entry.second >= L_[entry.first].size()
                        || L_[entry.first][entry.second] != position) {
                    return fail("PA* proposal-to-item link differs");
                }
                const bool migrated = (s_ > 0 && entry.first < static_cast<std::size_t>(s_))
                                      || (s_ < 0 && entry.first < static_cast<std::size_t>(-s_));
                const auto* expected_pool = (cur_ != migrated) ? &P1_ : &P2_;
                if (pool != expected_pool) return fail("PA* proposal belongs to the wrong migration pool");
            }
        }
        if (!std::isfinite(W_) || std::abs(total - W_) > 1e-12L * total) {
            return fail("PA* total mass differs from input");
        }
        return true;
    }
    void pop() {
        assert(weights_.size() > 0);
        size_t i = weights_.size() - 1;
        update(i, 0.0);
        weights_.pop_back();
        R_.pop_back();
        L_.pop_back();
        N_--;
    }

private:
    static double scaled_weight(double weight, double power) {
        const double scaled = weight / power;
        if (!std::isfinite(scaled) || (weight > 0.0 && scaled < std::numeric_limits<double>::min())
                || scaled >= static_cast<double>(std::numeric_limits<size_t>::max())) {
            throw std::range_error("PA* weight ratio is not representable");
        }
        return scaled;
    }

    void reconstruct() {
        W_ = 0.0;
        double correction = 0.0;
        for (const double weight : weights_) {
            if (!std::isfinite(weight) || weight < 0.0) {
                throw std::invalid_argument("PA* weights must be finite and nonnegative");
            }
            const double updated = W_ + weight;
            correction += W_ >= weight ? (W_ - updated) + weight : (weight - updated) + W_;
            W_ = updated;
        }
        W_ += correction;
        if (!std::isfinite(W_)) {
            throw std::overflow_error("PA* total exceeds double range");
        }
        avg_ = N_ > 0 ? W_ / static_cast<double>(N_) : 0.0;
        if (W_ > 0.0 && avg_ == 0.0) {
            throw std::range_error("PA* average is not representable in double");
        }
        prev_avg_ = avg_;
        s_ = 0;
        cur_ = true;
        P1_.clear();
        P2_.clear();
        R_.assign(N_, 0.0);
        L_.assign(N_, std::vector<size_t>());
        if (W_ > 0.0) construct();
    }

    void construct() {
        L_ = std::vector<std::vector<size_t>>(N_);
        for (size_t i = 0; i < N_; ++i) {
            double weight = weights_[i];
            size_t count = std::floor(scaled_weight(weight, avg_));
            for (size_t j = 0; j < count; ++j) {
                insert(i, true);
            }
            R_[i] = scaled_weight(weight, avg_) - count;
        }
    }

    void insert(size_t i, bool d) {
        if (!cur_) d = !d;
        auto& P_ = d ? P1_ : P2_;
        L_[i].push_back(P_.size());
        P_.emplace_back(i, L_[i].size() - 1);
    }

    void erase(size_t i, bool d) {
        assert(L_[i].size() > 0);
        if (!cur_) d = !d;
        auto& P_ = d ? P1_ : P2_;
        assert(P_.size() > 0);
        P_[L_[i].back()] = P_.back();
        L_[P_.back().first][P_.back().second] = L_[i].back();
        P_.pop_back();
        L_[i].pop_back();
    }

    std::vector<double> weights_;
    std::vector<double> R_;
    std::vector<std::pair<size_t, size_t>> P1_;
    std::vector<std::pair<size_t, size_t>> P2_;
    std::vector<std::vector<size_t>> L_;
    std::uniform_real_distribution<double> real_dist_;
    size_t N_;
    double W_;
    double avg_;
    double prev_avg_;
    int64_t s_;
    bool cur_;
    Counters counters_;
};

}
