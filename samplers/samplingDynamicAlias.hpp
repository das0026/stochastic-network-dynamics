#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "samplingBaseline.hpp"
#include "random.hpp"

class DynamicAliasSampler : public ISampler {
public:
    struct Stats {
        std::size_t total_buckets = 0;
        std::size_t active_buckets = 0;
        std::size_t empty_buckets = 0;
        std::size_t spare_candidates = 0;
        double residual_mass = 0.0;
        double p_redraw = 0.0;
        double S_tot = 0.0;
        double expected_attempts = 0.0;
        double avg_item_slots = 0.0;
        std::size_t max_item_slots = 0;
        std::size_t rebuild_count = 0;
    };

    void build(const std::vector<Probability>& weights) override {
        clear_state();
        rebuild_count_ = 0;
        initialize(weights);
    }

    void rebuild(const std::vector<Probability>& weights) {
        clear_state(false);
        ++rebuild_count_;
        initialize(weights);
    }

    std::size_t rebuild_count() const {
        return rebuild_count_;
    }

    EdgeId sample() override {
        auto try_sample = [&]() -> EdgeId {
            if (S_tot_ <= kEps || active_buckets_.empty()) {
                return kInvalidEdge;
            }
            const int retry_cap = std::max(1, max_retries_);
            for (int attempt = 0; attempt < retry_cap; ++attempt) {
                ++attempt_counters_;
                const std::size_t index = rng_.index(active_buckets_.size());
                const std::size_t bucket_index = to_index(active_buckets_[index]);
                const BucketHot& bucket = hot_[bucket_index];
                const double u = rng_.unit();
                if (u < bucket.prob) {
                    ++success_counters_;
                    return bucket.main;
                }
                if (u < bucket.prob + bucket.alias_mass) {
                    ++success_counters_;
                    return bucket.alias;
                }
            }
            return kInvalidEdge;
        };

        EdgeId result = try_sample();
        if (result != kInvalidEdge) {
            return result;
        }

        ++reject_counters_;
        // If repeated residual hits occur, rebuild to refresh bucket_unit and layout.
        rebuild(weights_);
        result = try_sample();
        if (result == kInvalidEdge) {
            ++reject_counters_;
        }
        return result;
    }

    void set_rng(const RngAdapter& rng) {
        rng_ = rng;
    }

    // max_retries = 0 => auto (ceil(log2(active_buckets)) on build).
    void set_max_retries(int max_retries) {
        if (max_retries > 0) {
            max_retries_ = max_retries;
            auto_retry_ = false;
        }
    }

    void update_weight(EdgeId item, Probability new_weight) override {
        if (item >= weights_.size()) {
            return;
        }

        ensure_capacity(static_cast<std::size_t>(item) + 1);

        const double clipped = std::max<Probability>(0.0, new_weight);
        const double current = weights_[item];
        const double delta = clipped - current;
        if (std::abs(delta) <= kEps) {
            return;
        }

        weights_[item] = clipped;
        total_weight_ += delta;
        total_delta_ += delta;
        if (bucket_unit_ <= kEps) {
            bucket_unit_ = 1.0;
        }

        const double normalized_delta = delta / bucket_unit_;
        if (normalized_delta > 0.0) {
            add_mass(item, normalized_delta);
        } else {
            remove_mass(item, -normalized_delta);
        }

        total_weight_ = std::max(total_weight_, 0.0);
#ifndef NDEBUG
        const double running_mass = std::accumulate(
            hot_.begin(),
            hot_.end(),
            0.0,
            [](double acc, const BucketHot& bucket) {
                return acc + bucket.prob + bucket.alias_mass;
            });
        const double expected_mass = total_weight_ / bucket_unit_;
        assert(std::abs(running_mass - S_tot_) < 1e-6);
        assert(std::abs(expected_mass - S_tot_) < 1e-6);
#endif
    }

    Probability total_weight() const override {
        return total_weight_;
    }

    Stats stats() const {
        Stats result;
        result.total_buckets = hot_.size();
        result.S_tot = S_tot_;
        result.rebuild_count = rebuild_count_;

        double residual_sum = 0.0;
        std::size_t active = 0;
        std::size_t empty = 0;
        std::size_t spare = 0;
        for (const BucketHot& bucket : hot_) {
            const double residual = bucket_residual(bucket);
            residual_sum += residual;
            if (bucket.prob + bucket.alias_mass > kEps) {
                ++active;
            }
            if (bucket.prob <= kEps && bucket.alias_mass <= kEps) {
                ++empty;
            }
            if (is_spare_candidate(bucket)) {
                ++spare;
            }
        }

        result.active_buckets = active;
        result.empty_buckets = empty;
        result.spare_candidates = spare;
        result.residual_mass = residual_sum;
        if (result.total_buckets > 0) {
            result.p_redraw = residual_sum / static_cast<double>(result.total_buckets);
        }
        if (S_tot_ > kEps && result.total_buckets > 0) {
            result.expected_attempts = static_cast<double>(result.total_buckets) / S_tot_;
        }

        std::size_t item_count = weights_.size();
        if (item_count == 0) {
            item_count = slot_head_.size();
        }
        if (item_count == 0) {
            item_count = 1;
        }
        double total_slots = 0.0;
        std::size_t max_slots = 0;
        for (std::size_t i = 0; i < item_count; ++i) {
            std::size_t slot_count = 0;
            if (i < slot_count_.size()) {
                slot_count = slot_count_[i];
            }
            total_slots += static_cast<double>(slot_count);
            if (slot_count > max_slots) {
                max_slots = slot_count;
            }
        }
        result.avg_item_slots = total_slots / static_cast<double>(item_count);
        result.max_item_slots = max_slots;
        return result;
    }

    SampleCounters consume_counters() {
        SampleCounters out{attempt_counters_, success_counters_, reject_counters_};
        attempt_counters_ = 0;
        success_counters_ = 0;
        reject_counters_ = 0;
        return out;
    }

private:
    enum class SlotKind : uint8_t { Main = 0, Alias = 1 };

    using BucketIndex = std::uint32_t;
    using PosIndex = std::uint32_t;
    using ItemPos = std::int32_t;

    struct BucketHot {
        EdgeId main = kInvalidEdge;
        EdgeId alias = kInvalidEdge;
        double prob = 0.0;
        double alias_mass = 0.0;
    };

    struct BucketCold {
        ItemPos pos_in_item_main = -1;
        ItemPos pos_in_item_alias = -1;
        ItemPos pos_in_spare_any = -1;
        ItemPos pos_in_spare_by_main = -1;
        PosIndex active_pos = kInvalidIndex;
        ItemPos alias_resid_pos = -1;
        ItemPos main_no_alias_pos = -1;
        PosIndex empty_pos = kInvalidIndex;
    };

    struct SlotNode {
        BucketIndex bucket = 0;
        SlotKind kind = SlotKind::Main;
        ItemPos next = -1;
        ItemPos prev = -1;
    };

    struct BucketListNode {
        BucketIndex bucket = 0;
        ItemPos next = -1;
        ItemPos prev = -1;
    };

    static constexpr double kEps = 1e-12;
    static constexpr int kRetryThreshold = 8;
    static constexpr EdgeId kInvalidEdge = std::numeric_limits<EdgeId>::max();
    static constexpr PosIndex kInvalidIndex = std::numeric_limits<PosIndex>::max();
    static constexpr ItemPos kInvalidItemPos = -1;

    std::vector<BucketHot> hot_;
    std::vector<BucketCold> cold_;
    std::vector<BucketIndex> active_buckets_;
    std::vector<BucketIndex> empty_buckets_;
    std::vector<BucketIndex> spare_any_;
    std::vector<BucketListNode> spare_by_main_pool_;
    std::vector<ItemPos> spare_by_main_free_;
    std::vector<ItemPos> spare_by_main_head_;

    std::vector<BucketListNode> alias_resid_pool_;
    std::vector<ItemPos> alias_resid_free_;
    std::vector<ItemPos> alias_resid_head_;

    std::vector<BucketListNode> main_no_alias_pool_;
    std::vector<ItemPos> main_no_alias_free_;
    std::vector<ItemPos> main_no_alias_head_;
    std::vector<SlotNode> slot_pool_;
    std::vector<ItemPos> slot_free_;
    std::vector<ItemPos> slot_head_;
    std::vector<std::uint32_t> slot_count_;
    std::vector<Probability> weights_;

    double total_weight_{0.0};
    double total_base_{0.0};
    double bucket_unit_{1.0};
    double total_delta_{0.0};
    double S_tot_{0.0};

    RngAdapter rng_{};
    std::size_t rebuild_count_{0};
    int max_retries_{8};
    bool auto_retry_{true};
    std::uint64_t attempt_counters_{0};
    std::uint64_t success_counters_{0};
    std::uint64_t reject_counters_{0};

    static double clamp01(double value) {
        if (value < 0.0) {
            return 0.0;
        }
        if (value > 1.0) {
            return 1.0;
        }
        return value;
    }

    static double clamp_residual(double value) {
        if (value < 0.0) {
            return 0.0;
        }
        if (value > 1.0) {
            return 1.0;
        }
        return value;
    }

    static std::size_t to_index(BucketIndex index) {
        return static_cast<std::size_t>(index);
    }

    static BucketIndex to_bucket_index(std::size_t index) {
        return static_cast<BucketIndex>(index);
    }

    ItemPos allocate_slot_node() {
        if (!slot_free_.empty()) {
            const ItemPos id = slot_free_.back();
            slot_free_.pop_back();
            return id;
        }
        slot_pool_.push_back(SlotNode{});
        return static_cast<ItemPos>(slot_pool_.size() - 1);
    }

    void release_slot_node(ItemPos id) {
        if (id >= 0) {
            slot_free_.push_back(id);
        }
    }

    void attach_slot(EdgeId item, ItemPos node_id) {
        if (item == kInvalidEdge || static_cast<std::size_t>(item) >= slot_head_.size()) {
            return;
        }
        SlotNode& node = slot_pool_[static_cast<std::size_t>(node_id)];
        node.prev = kInvalidItemPos;
        node.next = slot_head_[item];
        if (node.next != kInvalidItemPos) {
            slot_pool_[static_cast<std::size_t>(node.next)].prev = node_id;
        }
        slot_head_[item] = node_id;
        slot_count_[item] += 1;
    }

    void detach_slot(EdgeId item, ItemPos node_id) {
        if (item == kInvalidEdge || node_id == kInvalidItemPos) {
            return;
        }
        SlotNode& node = slot_pool_[static_cast<std::size_t>(node_id)];
        if (node.prev != kInvalidItemPos) {
            slot_pool_[static_cast<std::size_t>(node.prev)].next = node.next;
        } else if (static_cast<std::size_t>(item) < slot_head_.size()) {
            slot_head_[item] = node.next;
        }
        if (node.next != kInvalidItemPos) {
            slot_pool_[static_cast<std::size_t>(node.next)].prev = node.prev;
        }
        node.next = kInvalidItemPos;
        node.prev = kInvalidItemPos;
        if (static_cast<std::size_t>(item) < slot_count_.size() && slot_count_[item] > 0) {
            slot_count_[item] -= 1;
        }
        release_slot_node(node_id);
    }

    ItemPos allocate_bucket_list_node(std::vector<BucketListNode>& pool,
                                      std::vector<ItemPos>& free_list) {
        if (!free_list.empty()) {
            const ItemPos id = free_list.back();
            free_list.pop_back();
            return id;
        }
        pool.push_back(BucketListNode{});
        return static_cast<ItemPos>(pool.size() - 1);
    }

    void release_bucket_list_node(std::vector<ItemPos>& free_list, ItemPos id) {
        if (id >= 0) {
            free_list.push_back(id);
        }
    }

    void attach_bucket_list_node(std::vector<BucketListNode>& pool,
                                 std::vector<ItemPos>& heads,
                                 std::vector<ItemPos>& free_list,
                                 EdgeId item,
                                 BucketIndex bucket,
                                 ItemPos& pos) {
        if (item == kInvalidEdge || static_cast<std::size_t>(item) >= heads.size()) {
            return;
        }
        const ItemPos node_id = allocate_bucket_list_node(pool, free_list);
        BucketListNode& node = pool[static_cast<std::size_t>(node_id)];
        node.bucket = bucket;
        node.prev = kInvalidItemPos;
        node.next = heads[item];
        if (node.next != kInvalidItemPos) {
            pool[static_cast<std::size_t>(node.next)].prev = node_id;
        }
        heads[item] = node_id;
        pos = node_id;
    }

    void detach_bucket_list_node(std::vector<BucketListNode>& pool,
                                 std::vector<ItemPos>& heads,
                                 std::vector<ItemPos>& free_list,
                                 EdgeId item,
                                 ItemPos& pos) {
        if (item == kInvalidEdge || pos == kInvalidItemPos) {
            return;
        }
        BucketListNode& node = pool[static_cast<std::size_t>(pos)];
        if (node.prev != kInvalidItemPos) {
            pool[static_cast<std::size_t>(node.prev)].next = node.next;
        } else if (static_cast<std::size_t>(item) < heads.size()) {
            heads[item] = node.next;
        }
        if (node.next != kInvalidItemPos) {
            pool[static_cast<std::size_t>(node.next)].prev = node.prev;
        }
        node.next = kInvalidItemPos;
        node.prev = kInvalidItemPos;
        release_bucket_list_node(free_list, pos);
        pos = kInvalidItemPos;
    }

    static double bucket_residual(const BucketHot& bucket) {
        return clamp_residual(1.0 - bucket.prob - bucket.alias_mass);
    }

    void initialize(const std::vector<Probability>& weights) {
        weights_ = weights;
        total_weight_ = std::accumulate(weights_.begin(), weights_.end(), 0.0);
        total_base_ = total_weight_;

        const std::size_t item_count = weights_.size();
        slot_pool_.clear();
        slot_pool_.reserve(item_count * 2);
        slot_free_.clear();
        slot_free_.reserve(item_count);
        slot_head_.assign(item_count, kInvalidItemPos);
        slot_count_.assign(item_count, 0);
        spare_by_main_pool_.clear();
        spare_by_main_pool_.reserve(std::max<std::size_t>(1, item_count / 16));
        spare_by_main_free_.clear();
        spare_by_main_free_.reserve(std::max<std::size_t>(1, item_count / 16));
        spare_by_main_head_.assign(item_count, kInvalidItemPos);

        alias_resid_pool_.clear();
        alias_resid_pool_.reserve(std::max<std::size_t>(1, item_count / 8));
        alias_resid_free_.clear();
        alias_resid_free_.reserve(std::max<std::size_t>(1, item_count / 8));
        alias_resid_head_.assign(item_count, kInvalidItemPos);

        main_no_alias_pool_.clear();
        main_no_alias_pool_.reserve(std::max<std::size_t>(1, item_count / 8));
        main_no_alias_free_.clear();
        main_no_alias_free_.reserve(std::max<std::size_t>(1, item_count / 8));
        main_no_alias_head_.assign(item_count, kInvalidItemPos);

        if (item_count == 0 || total_weight_ <= kEps) {
            bucket_unit_ = 1.0;
            return;
        }

        bucket_unit_ = total_base_ / static_cast<double>(item_count);
        if (bucket_unit_ <= kEps) {
            bucket_unit_ = 1.0;
        }

        std::vector<double> scaled(item_count, 0.0);
        for (std::size_t i = 0; i < item_count; ++i) {
            scaled[i] = weights_[i] * static_cast<double>(item_count) / total_weight_;
        }

        std::vector<double> prob(item_count, 0.0);
        std::vector<std::size_t> alias(item_count, 0);
        std::vector<std::size_t> small;
        std::vector<std::size_t> large;
        small.reserve(item_count);
        large.reserve(item_count);

        for (std::size_t i = 0; i < item_count; ++i) {
            if (scaled[i] < 1.0) {
                small.push_back(i);
            } else {
                large.push_back(i);
            }
        }

        while (!small.empty() && !large.empty()) {
            const std::size_t s = small.back();
            small.pop_back();
            const std::size_t l = large.back();
            large.pop_back();

            prob[s] = scaled[s];
            alias[s] = l;
            scaled[l] = (scaled[l] + scaled[s]) - 1.0;

            if (scaled[l] < 1.0) {
                small.push_back(l);
            } else {
                large.push_back(l);
            }
        }

        while (!large.empty()) {
            prob[large.back()] = 1.0;
            alias[large.back()] = large.back();
            large.pop_back();
        }

        while (!small.empty()) {
            prob[small.back()] = 1.0;
            alias[small.back()] = small.back();
            small.pop_back();
        }

        hot_.reserve(item_count);
        cold_.reserve(item_count);
        active_buckets_.reserve(item_count);
        empty_buckets_.reserve(item_count);

        for (std::size_t i = 0; i < item_count; ++i) {
            BucketHot hot;
            BucketCold cold;
            hot.main = static_cast<EdgeId>(i);
            hot.prob = clamp01(prob[i]);
            hot.alias = kInvalidEdge;
            hot.alias_mass = 0.0;
            if (alias[i] != i && (1.0 - hot.prob) > kEps) {
                hot.alias = static_cast<EdgeId>(alias[i]);
                hot.alias_mass = clamp01(1.0 - hot.prob);
            }
            hot_.push_back(hot);
            cold_.push_back(cold);
            const BucketIndex bucket_index = to_bucket_index(hot_.size() - 1);

            attach_main(hot.main, bucket_index);
            if (hot.alias != kInvalidEdge) {
                attach_alias(hot.alias, bucket_index);
            }
            update_frontier_state(bucket_index);
        }

        S_tot_ = std::accumulate(
            hot_.begin(),
            hot_.end(),
            0.0,
            [](double acc, const BucketHot& bucket) {
                return acc + bucket.prob + bucket.alias_mass;
            });
        total_delta_ = 0.0;

        if (auto_retry_) {
            const std::size_t active = active_buckets_.size();
            const int guess = static_cast<int>(std::ceil(std::log2(static_cast<double>(std::max<std::size_t>(1, active)))));
            max_retries_ = std::max(1, guess);
        }
    }

    void clear_state(bool reset_counters = true) {
        hot_.clear();
        cold_.clear();
        active_buckets_.clear();
        empty_buckets_.clear();
        spare_any_.clear();
        spare_by_main_pool_.clear();
        spare_by_main_free_.clear();
        spare_by_main_head_.clear();
        alias_resid_pool_.clear();
        alias_resid_free_.clear();
        alias_resid_head_.clear();
        main_no_alias_pool_.clear();
        main_no_alias_free_.clear();
        main_no_alias_head_.clear();
        slot_pool_.clear();
        slot_free_.clear();
        slot_head_.clear();
        slot_count_.clear();
        weights_.clear();
        total_weight_ = 0.0;
        total_base_ = 0.0;
        bucket_unit_ = 1.0;
        total_delta_ = 0.0;
        S_tot_ = 0.0;
        if (reset_counters) {
            attempt_counters_ = 0;
            success_counters_ = 0;
            reject_counters_ = 0;
        }
    }

    void ensure_capacity(std::size_t size) {
        if (slot_head_.size() < size) {
            slot_head_.resize(size, kInvalidItemPos);
        }
        if (slot_count_.size() < size) {
            slot_count_.resize(size, 0);
        }
        if (spare_by_main_head_.size() < size) {
            spare_by_main_head_.resize(size, kInvalidItemPos);
        }
        if (alias_resid_head_.size() < size) {
            alias_resid_head_.resize(size, kInvalidItemPos);
        }
        if (main_no_alias_head_.size() < size) {
            main_no_alias_head_.resize(size, kInvalidItemPos);
        }
    }

    void attach_main(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        ensure_capacity(static_cast<std::size_t>(item) + 1);
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.pos_in_item_main != -1) {
            return;
        }
        const ItemPos node_id = allocate_slot_node();
        SlotNode& node = slot_pool_[static_cast<std::size_t>(node_id)];
        node.bucket = bucket_index;
        node.kind = SlotKind::Main;
        attach_slot(item, node_id);
        cold.pos_in_item_main = node_id;
    }

    void detach_main(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        BucketCold& cold = cold_[to_index(bucket_index)];
        const int pos = cold.pos_in_item_main;
        if (pos < 0) {
            return;
        }
        detach_slot(item, static_cast<ItemPos>(pos));
        cold.pos_in_item_main = -1;
    }

    void attach_alias(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        ensure_capacity(static_cast<std::size_t>(item) + 1);
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.pos_in_item_alias != -1) {
            return;
        }
        const ItemPos node_id = allocate_slot_node();
        SlotNode& node = slot_pool_[static_cast<std::size_t>(node_id)];
        node.bucket = bucket_index;
        node.kind = SlotKind::Alias;
        attach_slot(item, node_id);
        cold.pos_in_item_alias = node_id;
    }

    void detach_alias(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        BucketCold& cold = cold_[to_index(bucket_index)];
        const int pos = cold.pos_in_item_alias;
        if (pos < 0) {
            return;
        }
        detach_slot(item, static_cast<ItemPos>(pos));
        cold.pos_in_item_alias = -1;
    }

    void clear_main_slot(BucketIndex bucket_index) {
        BucketHot& hot = hot_[to_index(bucket_index)];
        const EdgeId item = hot.main;
        if (item == kInvalidEdge) {
            return;
        }
        unmark_spare(bucket_index);
        erase_from_alias_resid(item, bucket_index);
        erase_from_main_no_alias(item, bucket_index);
        detach_main(item, bucket_index);
        hot.main = kInvalidEdge;
    }

    void clear_alias_slot(BucketIndex bucket_index) {
        BucketHot& hot = hot_[to_index(bucket_index)];
        const EdgeId item = hot.alias;
        if (item == kInvalidEdge) {
            return;
        }
        detach_alias(item, bucket_index);
        hot.alias = kInvalidEdge;
    }

    static bool is_spare_candidate(const BucketHot& bucket) {
        return bucket.main != kInvalidEdge && bucket.alias == kInvalidEdge && bucket.prob > kEps && bucket_residual(bucket) > kEps;
    }

    static bool has_alias_residual(const BucketHot& bucket) {
        return bucket.main != kInvalidEdge && bucket.alias != kInvalidEdge && bucket_residual(bucket) > kEps;
    }

    void mark_spare(BucketIndex bucket_index) {
        BucketHot& hot = hot_[to_index(bucket_index)];
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (!is_spare_candidate(hot)) {
            unmark_spare(bucket_index);
            return;
        }

        if (cold.pos_in_spare_any == -1) {
            cold.pos_in_spare_any = static_cast<ItemPos>(spare_any_.size());
            spare_any_.push_back(bucket_index);
        }

        EdgeId main = hot.main;
        if (main != kInvalidEdge) {
            ensure_capacity(static_cast<std::size_t>(main) + 1);
            if (cold.pos_in_spare_by_main == -1) {
                attach_bucket_list_node(
                    spare_by_main_pool_,
                    spare_by_main_head_,
                    spare_by_main_free_,
                    main,
                    bucket_index,
                    cold.pos_in_spare_by_main);
            }
        }
    }

    void unmark_spare(BucketIndex bucket_index) {
        BucketHot& hot = hot_[to_index(bucket_index)];
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.pos_in_spare_any != -1) {
            const int pos = cold.pos_in_spare_any;
            if (!spare_any_.empty() && pos >= 0 && static_cast<std::size_t>(pos) < spare_any_.size()) {
                const BucketIndex last = spare_any_.back();
                spare_any_[pos] = last;
                cold_[to_index(last)].pos_in_spare_any = static_cast<ItemPos>(pos);
                spare_any_.pop_back();
            }
            cold.pos_in_spare_any = -1;
        }
        if (cold.pos_in_spare_by_main != -1) {
            const EdgeId main = hot.main;
            if (main != kInvalidEdge) {
                detach_bucket_list_node(
                    spare_by_main_pool_,
                    spare_by_main_head_,
                    spare_by_main_free_,
                    main,
                    cold.pos_in_spare_by_main);
            }
        }
    }

    void add_to_active(BucketIndex bucket_index) {
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.active_pos != kInvalidIndex) {
            return;
        }
        cold.active_pos = static_cast<PosIndex>(active_buckets_.size());
        active_buckets_.push_back(bucket_index);
    }

    void erase_from_active(BucketIndex bucket_index) {
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.active_pos == kInvalidIndex) {
            return;
        }
        const std::size_t pos = cold.active_pos;
        if (!active_buckets_.empty() && pos < active_buckets_.size()) {
            const BucketIndex last = active_buckets_.back();
            active_buckets_[pos] = last;
            cold_[to_index(last)].active_pos = static_cast<PosIndex>(pos);
            active_buckets_.pop_back();
        }
        cold.active_pos = kInvalidIndex;
    }

    void add_to_alias_resid(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        ensure_capacity(static_cast<std::size_t>(item) + 1);
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.alias_resid_pos != kInvalidItemPos) {
            return;
        }
        attach_bucket_list_node(
            alias_resid_pool_,
            alias_resid_head_,
            alias_resid_free_,
            item,
            bucket_index,
            cold.alias_resid_pos);
    }

    void erase_from_alias_resid(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.alias_resid_pos == kInvalidItemPos) {
            return;
        }
        detach_bucket_list_node(
            alias_resid_pool_,
            alias_resid_head_,
            alias_resid_free_,
            item,
            cold.alias_resid_pos);
    }

    void add_to_main_no_alias(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        ensure_capacity(static_cast<std::size_t>(item) + 1);
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.main_no_alias_pos != kInvalidItemPos) {
            return;
        }
        attach_bucket_list_node(
            main_no_alias_pool_,
            main_no_alias_head_,
            main_no_alias_free_,
            item,
            bucket_index,
            cold.main_no_alias_pos);
    }

    void erase_from_main_no_alias(EdgeId item, BucketIndex bucket_index) {
        if (item == kInvalidEdge) {
            return;
        }
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.main_no_alias_pos == kInvalidItemPos) {
            return;
        }
        detach_bucket_list_node(
            main_no_alias_pool_,
            main_no_alias_head_,
            main_no_alias_free_,
            item,
            cold.main_no_alias_pos);
    }

    void add_to_empty(BucketIndex bucket_index) {
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.empty_pos != kInvalidIndex) {
            return;
        }
        cold.empty_pos = static_cast<PosIndex>(empty_buckets_.size());
        empty_buckets_.push_back(bucket_index);
    }

    void erase_from_empty(BucketIndex bucket_index) {
        BucketCold& cold = cold_[to_index(bucket_index)];
        if (cold.empty_pos == kInvalidIndex) {
            return;
        }
        const std::size_t pos = cold.empty_pos;
        if (!empty_buckets_.empty() && pos < empty_buckets_.size()) {
            const BucketIndex last = empty_buckets_.back();
            empty_buckets_[pos] = last;
            cold_[to_index(last)].empty_pos = static_cast<PosIndex>(pos);
            empty_buckets_.pop_back();
        }
        cold.empty_pos = kInvalidIndex;
    }

    void update_frontier_state(BucketIndex bucket_index) {
        BucketHot& hot = hot_[to_index(bucket_index)];
        const double sum_prob = hot.prob + hot.alias_mass;

        const bool empty = sum_prob <= kEps;
        if (empty) {
            unmark_spare(bucket_index);
            erase_from_active(bucket_index);

            clear_main_slot(bucket_index);
            clear_alias_slot(bucket_index);
            hot.alias_mass = 0.0;
            hot.prob = 0.0;
            add_to_empty(bucket_index);
            return;
        }

        erase_from_empty(bucket_index);

        if (is_spare_candidate(hot)) {
            mark_spare(bucket_index);
        } else {
            unmark_spare(bucket_index);
        }

        if (has_alias_residual(hot)) {
            add_to_alias_resid(hot.main, bucket_index);
        } else {
            erase_from_alias_resid(hot.main, bucket_index);
        }

        // Track main-only residual buckets (main valid, no alias, residual>0).
        const double residual = bucket_residual(hot);
        if (hot.main != kInvalidEdge && hot.alias == kInvalidEdge && residual > kEps && hot.prob > kEps) {
            add_to_main_no_alias(hot.main, bucket_index);
        } else {
            erase_from_main_no_alias(hot.main, bucket_index);
        }

        if (sum_prob > kEps) {
            add_to_active(bucket_index);
        } else {
            erase_from_active(bucket_index);
        }
    }

    BucketIndex acquire_empty_bucket() {
        while (!empty_buckets_.empty()) {
            const BucketIndex bucket_index = empty_buckets_.back();
            empty_buckets_.pop_back();
            BucketHot& hot = hot_[to_index(bucket_index)];
            BucketCold& cold = cold_[to_index(bucket_index)];
            cold.empty_pos = kInvalidIndex;
            if (hot.prob <= kEps && hot.alias_mass <= kEps) {
                return bucket_index;
            }
            update_frontier_state(bucket_index);
        }

        hot_.push_back(BucketHot{});
        cold_.push_back(BucketCold{});
        return to_bucket_index(hot_.size() - 1);
    }

    BucketIndex acquire_spare_for_main(EdgeId item) {
        if (item == kInvalidEdge || static_cast<std::size_t>(item) >= spare_by_main_head_.size()) {
            return kInvalidIndex;
        }
        ItemPos node_id = spare_by_main_head_[item];
        while (node_id != kInvalidItemPos) {
            const BucketListNode node = spare_by_main_pool_[static_cast<std::size_t>(node_id)];
            node_id = node.next;
            const BucketIndex bucket_index = node.bucket;
            const BucketHot& hot = hot_[to_index(bucket_index)];
            if (!is_spare_candidate(hot) || hot.main != item) {
                unmark_spare(bucket_index);
                update_frontier_state(bucket_index);
                node_id = spare_by_main_head_[item];
                continue;
            }
            unmark_spare(bucket_index);
            return bucket_index;
        }
        return kInvalidIndex;
    }

    BucketIndex acquire_spare_any() {
        while (!spare_any_.empty()) {
            const BucketIndex bucket_index = spare_any_.back();
            const BucketHot& hot = hot_[to_index(bucket_index)];
            if (!is_spare_candidate(hot)) {
                unmark_spare(bucket_index);
                update_frontier_state(bucket_index);
                continue;
            }
            unmark_spare(bucket_index);
            return bucket_index;
        }
        return kInvalidIndex;
    }

    double fill_alias_slots(EdgeId item, double mass) {
        if (mass <= kEps || static_cast<std::size_t>(item) >= slot_head_.size()) {
            return mass;
        }
        ItemPos node_id = slot_head_[item];
        while (node_id != kInvalidItemPos && mass > kEps) {
            const SlotNode node = slot_pool_[static_cast<std::size_t>(node_id)];
            node_id = node.next;
            if (node.kind != SlotKind::Alias) {
                continue;
            }
            BucketHot& hot = hot_[to_index(node.bucket)];
            const double residual = bucket_residual(hot);
            if (hot.alias != item || residual <= kEps) {
                continue;
            }
            const double take = std::min(mass, residual);
            hot.alias_mass += take;
            hot.alias_mass = clamp01(hot.alias_mass);
            S_tot_ += take;
            mass -= take;
            update_frontier_state(node.bucket);
        }
        return mass;
    }

    double fill_main_slots(EdgeId item, double mass) {
        if (mass <= kEps) {
            return mass;
        }

        // Step 2: use buckets where main=item, alias exists, residual>0.
        if (static_cast<std::size_t>(item) < alias_resid_head_.size()) {
            ItemPos node_id = alias_resid_head_[item];
            while (node_id != kInvalidItemPos && mass > kEps) {
                const BucketListNode node = alias_resid_pool_[static_cast<std::size_t>(node_id)];
                node_id = node.next;
                const BucketIndex bucket_index = node.bucket;
                BucketHot& hot = hot_[to_index(bucket_index)];
                if (!has_alias_residual(hot)) {
                    update_frontier_state(bucket_index);
                    node_id = alias_resid_head_[item];
                    continue;
                }

                const double residual = bucket_residual(hot);
                const double take = std::min(mass, residual);
                hot.prob += take;
                hot.prob = clamp01(hot.prob);
                S_tot_ += take;
                mass -= take;
                update_frontier_state(bucket_index);
            }
        }

        if (mass <= kEps) {
            return mass;
        }

        // Step 3: use buckets where main=item, no alias, residual>0 (tracked list).
        if (static_cast<std::size_t>(item) < main_no_alias_head_.size()) {
            ItemPos node_id = main_no_alias_head_[item];
            while (node_id != kInvalidItemPos && mass > kEps) {
                const BucketListNode node = main_no_alias_pool_[static_cast<std::size_t>(node_id)];
                node_id = node.next;
                const BucketIndex bucket_index = node.bucket;
                BucketHot& hot = hot_[to_index(bucket_index)];
                if (!(hot.main != kInvalidEdge && hot.alias == kInvalidEdge && bucket_residual(hot) > kEps)) {
                    update_frontier_state(bucket_index);
                    node_id = main_no_alias_head_[item];
                    continue;
                }
                const double residual = bucket_residual(hot);
                const double take = std::min(mass, residual);
                hot.prob += take;
                hot.prob = clamp01(hot.prob);
                S_tot_ += take;
                mass -= take;
                update_frontier_state(bucket_index);
            }
        }

        if (mass <= kEps) {
            return mass;
        }

        // Fallback: use spare_for_main if still available.
        while (mass > kEps) {
            const BucketIndex bucket_index = acquire_spare_for_main(item);
            if (bucket_index == kInvalidIndex) {
                break;
            }
            BucketHot& hot = hot_[to_index(bucket_index)];
            const double residual = bucket_residual(hot);
            const double take = std::min(mass, residual);
            hot.prob += take;
            hot.prob = clamp01(hot.prob);
            S_tot_ += take;
            mass -= take;
            update_frontier_state(bucket_index);
        }
        return mass;
    }

    double fill_spare_alias_slots(EdgeId item, double mass) {
        while (mass > kEps) {
            const BucketIndex bucket_index = acquire_spare_any();
            if (bucket_index == kInvalidIndex) {
                break;
            }
            BucketHot& hot = hot_[to_index(bucket_index)];
            const double residual = bucket_residual(hot);
            const double take = std::min(mass, residual);
            hot.alias = item;
            attach_alias(item, bucket_index);
            hot.alias_mass += take;
            hot.alias_mass = clamp01(hot.alias_mass);
            S_tot_ += take;
            mass -= take;
            update_frontier_state(bucket_index);
        }
        return mass;
    }

    void add_mass(EdgeId item, double mass) {
        double remaining = mass;
        remaining = fill_alias_slots(item, remaining);
        remaining = fill_main_slots(item, remaining);
        remaining = fill_spare_alias_slots(item, remaining);

        while (remaining > kEps) {
            const BucketIndex bucket_index = acquire_empty_bucket();
            BucketHot& hot = hot_[to_index(bucket_index)];
            const double take = std::min(remaining, 1.0);
            hot.main = item;
            hot.prob = take;
            hot.alias = kInvalidEdge;
            hot.alias_mass = 0.0;
            attach_main(item, bucket_index);
            S_tot_ += take;
            remaining -= take;
            update_frontier_state(bucket_index);
        }
    }

    double remove_alias_mass(EdgeId item, double mass) {
        if (mass <= kEps || static_cast<std::size_t>(item) >= slot_head_.size()) {
            return mass;
        }
        ItemPos node_id = slot_head_[item];
        while (node_id != kInvalidItemPos && mass > kEps) {
            const SlotNode node = slot_pool_[static_cast<std::size_t>(node_id)];
            node_id = node.next;
            if (node.kind != SlotKind::Alias) {
                continue;
            }
            BucketHot& hot = hot_[to_index(node.bucket)];
            if (hot.alias != item || hot.alias_mass <= kEps) {
                continue;
            }
            const double take = std::min(hot.alias_mass, mass);
            hot.alias_mass -= take;
            hot.alias_mass = clamp01(hot.alias_mass);
            S_tot_ -= take;
            mass -= take;
            if (hot.alias_mass <= kEps) {
                clear_alias_slot(node.bucket);
            }
            update_frontier_state(node.bucket);
        }
        return mass;
    }

    double remove_main_mass(EdgeId item, double mass) {
        if (mass <= kEps || static_cast<std::size_t>(item) >= slot_head_.size()) {
            return mass;
        }
        ItemPos node_id = slot_head_[item];
        while (node_id != kInvalidItemPos && mass > kEps) {
            const SlotNode node = slot_pool_[static_cast<std::size_t>(node_id)];
            node_id = node.next;
            if (node.kind != SlotKind::Main) {
                continue;
            }
            BucketHot& hot = hot_[to_index(node.bucket)];
            if (hot.prob <= kEps) {
                continue;
            }
            const double take = std::min(hot.prob, mass);
            hot.prob -= take;
            hot.prob = clamp01(hot.prob);
            S_tot_ -= take;
            mass -= take;
            if (hot.prob <= kEps) {
                clear_main_slot(node.bucket);
            }
            update_frontier_state(node.bucket);
        }
        return mass;
    }

    void remove_mass(EdgeId item, double mass) {
        double remaining = remove_alias_mass(item, mass);
        remaining = remove_main_mass(item, remaining);
        if (remaining > kEps) {
            S_tot_ -= remaining;
            if (S_tot_ < 0.0) {
                S_tot_ = 0.0;
            }
        }
    }
};
