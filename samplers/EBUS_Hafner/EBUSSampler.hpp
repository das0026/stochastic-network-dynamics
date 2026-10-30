#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "../samplingBaseline.hpp"

namespace ebus {

class EBUSSampler : public ISampler {
public:
    void build(const std::vector<Probability>& weights) override {
        weights_ = weights;
        sanitize_weights();
        total_weight_ = std::accumulate(weights_.begin(), weights_.end(), 0.0);
        entries_.assign(weights_.size(), Entry{});
        reset_levels();
        for (EdgeId edge = 0; edge < weights_.size(); ++edge) {
            const Probability w = weights_[edge];
            if (w <= 0.0) {
                continue;
            }
            const Encoded enc = encode_weight(w);
            insert(edge, enc);
        }
        rebuild_tree();
    }

    EdgeId sample() override {
        if (total_weight_ <= 0.0 || level_tree_.size() == 0) {
            return kInvalidEdge;
        }
        const Probability total = level_tree_.total();
        if (total <= 0.0) {
            return kInvalidEdge;
        }
        const double draw = Random::uniform_close_open() * total;
        const EdgeId level_idx = level_tree_.find_prefix(draw);
        if (level_idx == kInvalidEdge || level_idx >= levels_.size()) {
            return kInvalidEdge;
        }
        return sample_within_level(static_cast<std::size_t>(level_idx));
    }

    void update_weight(EdgeId edge, Probability weight) override {
        if (edge >= weights_.size()) {
            return;
        }
        const Probability next = sanitize(weight);
        total_weight_ += next - weights_[edge];
        if (entries_[edge].level != kInvalidLevel) {
            remove(edge);
        }
        weights_[edge] = next;
        if (next > 0.0) {
            insert(edge, encode_weight(next));
        }
    }

    Probability total_weight() const override {
        return total_weight_;
    }

private:
    static constexpr int kMinExponent = -1075;
    static constexpr int kMaxExponent = 1024;
    static constexpr int kLevelCount = kMaxExponent - kMinExponent + 1;
    static constexpr int kSignificandBits = 63;
    static constexpr int kInvalidLevel = -1;

    struct Encoded {
        int level{kInvalidLevel};
        uint64_t significand{0};
        int exponent{0};
    };

    struct Entry {
        int level{kInvalidLevel};
        std::size_t slot{0};
        uint64_t significand{0};
    };

    struct LevelData {
        std::vector<EdgeId> edges;
        std::vector<uint64_t> significands;
        unsigned __int128 sum{0};
    };

    void reset_levels() {
        levels_.assign(kLevelCount, LevelData{});
        level_totals_.assign(kLevelCount, 0.0);
        level_tree_.clear();
    }

    void rebuild_tree() {
        for (std::size_t idx = 0; idx < levels_.size(); ++idx) {
            level_totals_[idx] = level_weight(idx);
        }
        level_tree_.build(level_totals_);
    }

    static Probability sanitize(Probability value) {
        if (!std::isfinite(value) || value <= 0.0) {
            return 0.0;
        }
        return value;
    }

    void sanitize_weights() {
        for (Probability& w : weights_) {
            w = sanitize(w);
        }
    }

    int exponent_from_level(std::size_t level_idx) const {
        return kMinExponent + static_cast<int>(level_idx);
    }

    Probability level_weight(std::size_t level_idx) const {
        const LevelData& level = levels_[level_idx];
        if (level.sum == 0) {
            return 0.0;
        }
        const int exponent = exponent_from_level(level_idx);
        const long double scaled = static_cast<long double>(level.sum);
        const long double value = std::ldexp(scaled, exponent - kSignificandBits);
        if (!std::isfinite(static_cast<double>(value))) {
            return std::numeric_limits<Probability>::max();
        }
        return static_cast<Probability>(value);
    }

    Encoded encode_weight(Probability weight) const {
        Encoded enc{};
        if (weight <= 0.0 || !std::isfinite(weight)) {
            return enc;
        }
        int exponent = 0;
        double mantissa = std::frexp(weight, &exponent); // weight = mantissa * 2^exponent, mantissa in [0.5, 1)
        mantissa *= 2.0;
        exponent -= 1;
        const long double scaled = std::ldexp(static_cast<long double>(mantissa), kSignificandBits);
        uint64_t significand = static_cast<uint64_t>(scaled);
        if (significand == 0) {
            significand = 1;
        }
        int level = exponent - kMinExponent;
        if (level < 0) {
            level = 0;
        }
        if (level >= kLevelCount) {
            level = kLevelCount - 1;
        }
        enc.level = level;
        enc.significand = significand;
        enc.exponent = exponent;
        return enc;
    }

    void insert(EdgeId edge, const Encoded& enc) {
        if (enc.level == kInvalidLevel || enc.significand == 0) {
            return;
        }
        LevelData& level = levels_[enc.level];
        level.edges.push_back(edge);
        level.significands.push_back(enc.significand);
        level.sum += static_cast<unsigned __int128>(enc.significand);
        entries_[edge].level = enc.level;
        entries_[edge].slot = level.edges.size() - 1;
        entries_[edge].significand = enc.significand;
        touch_level(enc.level);
    }

    void remove(EdgeId edge) {
        Entry& entry = entries_[edge];
        const int level_idx = entry.level;
        if (level_idx == kInvalidLevel) {
            return;
        }
        LevelData& level = levels_[level_idx];
        const std::size_t pos = entry.slot;
        const std::size_t last = level.edges.size() - 1;
        const uint64_t removed_significand = entry.significand;

        if (pos != last) {
            level.edges[pos] = level.edges[last];
            level.significands[pos] = level.significands[last];
            Entry& moved = entries_[level.edges[pos]];
            moved.slot = pos;
        }

        level.edges.pop_back();
        level.significands.pop_back();
        level.sum -= static_cast<unsigned __int128>(removed_significand);
        entry.level = kInvalidLevel;
        entry.slot = 0;
        entry.significand = 0;
        touch_level(level_idx);
    }

    void touch_level(int level_idx) {
        if (level_idx < 0 || static_cast<std::size_t>(level_idx) >= levels_.size()) {
            return;
        }
        const Probability new_weight = level_weight(level_idx);
        const Probability delta = new_weight - level_totals_[level_idx];
        level_totals_[level_idx] = new_weight;
        level_tree_.update(static_cast<std::size_t>(level_idx), delta);
    }

    EdgeId sample_within_level(std::size_t level_idx) {
        LevelData& level = levels_[level_idx];
        if (level.edges.empty()) {
            return kInvalidEdge;
        }
        while (true) {
            const std::size_t count = level.edges.size();
            if (count == 0) {
                return kInvalidEdge;
            }
            const std::size_t slot = Random::uniform_index(count);
            const uint64_t limit = level.significands[slot];
            const uint64_t draw = Random::uniform_uint64();
            if (draw < limit) {
                return level.edges[slot];
            }
        }
    }

    std::vector<Probability> weights_;
    Probability total_weight_{0.0};
    std::vector<Entry> entries_;
    std::vector<LevelData> levels_;
    std::vector<Probability> level_totals_;
    FenwickTree level_tree_;
};

} // namespace ebus

