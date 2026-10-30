#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "samplingBaseline.hpp"
#include "random.hpp"
#include "daDiagnostics.hpp"
#include "daPrecision.hpp"

struct DynamicAliasDefaultRng {
    static std::size_t index(std::size_t upper) {
        return Random::uniform_index(upper);
    }

    static double unit() {
        return Random::uniform_close_open();
    }
};

template <typename RandomSource, typename MassType = da_precision::Mass>
class BasicDynamicAliasSampler : public ISampler {
public:
    using mass_type = MassType;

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
        double normalization_unit = 1.0;
        double utilization = 0.0;
        std::uint64_t update_count = 0;
        std::uint64_t bin_adjustments = 0;
        std::uint64_t last_update_adjustments = 0;
        std::uint64_t max_update_adjustments = 0;
        double mean_adjustments_per_update = 0.0;
    };

    void build(const std::vector<Probability>& weights) override {
        const std::vector<Probability> snapshot(weights);
        initialize(snapshot);
        rebuild_count_ = 0;
        attempt_counters_ = 0;
        success_counters_ = 0;
        reject_counters_ = 0;
    }

    void rebuild(const std::vector<Probability>& weights) {
        const std::vector<Probability> snapshot(weights);
        initialize(snapshot);
        ++rebuild_count_;
    }

    void rebuild() {
        rebuild(weights_);
    }

    std::size_t rebuild_count() const {
        return rebuild_count_;
    }

    EdgeId sample() override {
        return collect_counters_ ? sample_impl<true>() : sample_impl<false>();
    }

    template <bool CollectCounters>
    EdgeId sample_impl() {
        if (active_buckets_.empty()) {
            return kInvalidEdge;
        }
        while (true) {
            if constexpr (CollectCounters) ++attempt_counters_;
            const Position bucket_index = active_buckets_[rng_.index(active_buckets_.size())];
            const BucketHot& bucket = hot_[bucket_index];
            const Mass draw = rng_.unit();
            if (draw < bucket.prob) {
                if constexpr (CollectCounters) ++success_counters_;
                return bucket.main;
            }
            if (draw < bucket.prob + bucket.alias_mass) {
                if constexpr (CollectCounters) ++success_counters_;
                return bucket.alias;
            }
            if constexpr (CollectCounters) ++reject_counters_;
        }
    }

    void set_rng(const RandomSource& rng) {
        rng_ = rng;
    }

    void set_diagnostics(DaDiagnostics* diagnostics) {
        diagnostics_ = diagnostics;
    }

    void observe_diagnostics() const {
        if (diagnostics_) {
            diagnostics_->observe(utilization());
        }
    }

    void update_weight(EdgeId item, Probability new_weight) override {
        if (item >= weights_.size()) {
            throw std::out_of_range("DA update item is outside the fixed item set");
        }
        if (!std::isfinite(new_weight) || new_weight < 0.0) {
            throw std::invalid_argument("DA weights must be finite and nonnegative");
        }
        if (diagnostics_) {
            diagnostics_->record_update();
        }
        const Probability current = weights_[item];
        if (new_weight == current) {
            return;
        }
        Mass delta = (static_cast<Mass>(new_weight) - current) / bucket_unit_;
        bool clear_portions = new_weight == 0.0;
        if constexpr (std::numeric_limits<Mass>::digits == std::numeric_limits<double>::digits) {
            const Mass target = static_cast<Mass>(new_weight) / bucket_unit_;
            if (!std::isfinite(target) || (new_weight > 0.0 && target == Mass{0})) {
                throw std::range_error("DA update is not representable in the selected precision");
            }
            const auto& represented = represented_mass_[item];
            delta = (target - represented.sum) - represented.correction;
            clear_portions = clear_portions || (delta < Mass{0} && target < represented.value() / Mass{2});
        }
        if (!std::isfinite(delta) || (delta == Mass{0} &&
                std::numeric_limits<Mass>::digits != std::numeric_limits<double>::digits)) {
            throw std::range_error("DA update is not representable in the selected precision");
        }
        Accumulator next_total = total_weight_;
        next_total.add(-static_cast<Mass>(current));
        next_total.add(new_weight);
        if (!std::isfinite(next_total.value())) {
            throw std::overflow_error("DA total weight exceeds the selected precision");
        }
        if (delta > Mass{0}) {
            add_mass(item, delta);
        } else if (delta < Mass{0} || clear_portions) {
            remove_mass(item, -delta, clear_portions);
            if (new_weight > 0.0 && positive_portions_empty(item)) {
                add_mass(item, static_cast<Mass>(new_weight) / bucket_unit_);
            }
        }
        total_weight_ = next_total;
        weights_[item] = new_weight;
        if (active_buckets_.empty()) {
            total_weight_ = Accumulator{};
        }
    }

    Probability total_weight() const override {
        return static_cast<Probability>(std::max(Mass{0}, total_weight_.value()));
    }

    double utilization() const {
        if (active_buckets_.empty()) {
            return 0.0;
        }
        const Mass occupied = total_weight_.value() / bucket_unit_;
        return static_cast<double>(std::clamp(occupied / static_cast<Mass>(active_buckets_.size()), Mass{0}, Mass{1}));
    }

    double normalization_unit() const {
        return static_cast<double>(bucket_unit_);
    }

    std::uint64_t update_count() const {
        return diagnostics_ ? diagnostics_->updates : 0;
    }

    std::uint64_t bin_adjustment_count() const {
        return diagnostics_ ? diagnostics_->bin_adjustments : 0;
    }

    Stats stats() const {
        Stats result;
        result.total_buckets = hot_.size();
        result.active_buckets = active_buckets_.size();
        result.empty_buckets = empty_buckets_.size();
        result.spare_candidates = free_alias_buckets_.size();
        result.S_tot = static_cast<double>(total_weight_.value() / bucket_unit_);
        result.rebuild_count = rebuild_count_;
        result.normalization_unit = normalization_unit();
        result.utilization = utilization();
        if (!active_buckets_.empty()) {
            result.residual_mass = std::max(0.0, static_cast<double>(active_buckets_.size()) - result.S_tot);
            result.p_redraw = 1.0 - result.utilization;
            result.expected_attempts = result.utilization > 0.0
                                           ? 1.0 / result.utilization
                                           : std::numeric_limits<double>::infinity();
        }
        std::vector<std::size_t> portions(weights_.size(), 0);
        std::size_t total_portions = 0;
        for (const auto& bucket : hot_) {
            if (bucket.prob > Mass{0}) {
                ++portions[bucket.main];
                ++total_portions;
            }
            if (bucket.alias_mass > Mass{0}) {
                ++portions[bucket.alias];
                ++total_portions;
            }
        }
        if (!portions.empty()) {
            result.avg_item_slots = static_cast<double>(total_portions) / portions.size();
            result.max_item_slots = *std::max_element(portions.begin(), portions.end());
        }
        if (diagnostics_) {
            result.update_count = diagnostics_->updates;
            result.bin_adjustments = diagnostics_->bin_adjustments;
            result.last_update_adjustments = diagnostics_->last_update_adjustments;
            result.max_update_adjustments = diagnostics_->max_update_adjustments;
            result.mean_adjustments_per_update = diagnostics_->mean_adjustments();
        }
        return result;
    }

    SampleCounters consume_counters() {
        const SampleCounters result{attempt_counters_, success_counters_, reject_counters_};
        attempt_counters_ = 0;
        success_counters_ = 0;
        reject_counters_ = 0;
        return result;
    }

    bool validate(std::string* message = nullptr) const {
        auto fail = [&](const std::string& reason) {
            if (message) {
                *message = reason;
            }
            return false;
        };
        std::vector<long double> represented(weights_.size(), 0.0L);
        std::array<std::vector<bool>, 4> visited;
        for (auto& index_visited : visited) {
            index_visited.assign(hot_.size(), false);
        }
        for (std::size_t kind = 0; kind < indices_.size(); ++kind) {
            const auto& index = indices_[kind];
            for (std::size_t item = 0; item < weights_.size(); ++item) {
                Position previous = kNoPosition;
                Position node_id = index.heads[item];
                std::size_t traversed = 0;
                while (node_id != kNoPosition) {
                    if (node_id >= index.nodes.size() || ++traversed > hot_.size()) {
                        return fail("DA index contains an invalid node or a cycle");
                    }
                    const auto& node = index.nodes[node_id];
                    if (node.bucket >= hot_.size() || visited[kind][node.bucket]) {
                        return fail("DA index contains an invalid or duplicate bin");
                    }
                    const auto& membership = cold_[node.bucket].memberships[kind];
                    if (node.previous != previous || membership.owner != item ||
                        membership.node != node_id || desired_owner(node.bucket, kind) != item) {
                        return fail("DA index membership or back pointer is inconsistent");
                    }
                    visited[kind][node.bucket] = true;
                    previous = node_id;
                    node_id = node.next;
                }
            }
        }
        auto valid_global_index = [&](const std::vector<Position>& bins, GlobalIndex kind) {
            for (std::size_t position = 0; position < bins.size(); ++position) {
                if (bins[position] >= cold_.size() ||
                    global_position(cold_[bins[position]], kind) != position) {
                    return false;
                }
            }
            return true;
        };
        if (!valid_global_index(active_buckets_, GlobalIndex::Active) ||
            !valid_global_index(empty_buckets_, GlobalIndex::Empty) ||
            !valid_global_index(free_alias_buckets_, GlobalIndex::FreeAlias)) {
            return fail("DA global index back pointer is inconsistent");
        }
        for (std::size_t bucket_index = 0; bucket_index < hot_.size(); ++bucket_index) {
            const auto& bucket = hot_[bucket_index];
            const auto& cold = cold_[bucket_index];
            if (bucket.prob < Mass{0} || bucket.alias_mass < Mass{0} ||
                bucket.prob + bucket.alias_mass > Mass{1}) {
                return fail("DA bin capacity invariant is violated");
            }
            if ((bucket.prob > Mass{0} && bucket.main >= weights_.size()) ||
                (bucket.alias_mass > Mass{0} && bucket.alias >= weights_.size()) ||
                (bucket.alias_mass == Mass{0} && bucket.alias != kInvalidEdge)) {
                return fail("DA positive portion or cleared alias has an invalid identifier");
            }
            const bool active = bucket.prob + bucket.alias_mass > Mass{0};
            if (!active && (bucket.main != kInvalidEdge || bucket.alias != kInvalidEdge)) {
                return fail("DA empty bin retains an identifier");
            }
            if ((cold.active != kNoPosition) != active ||
                (cold.empty != kNoPosition) == active ||
                (cold.free_alias != kNoPosition) !=
                    (active && bucket.alias == kInvalidEdge && residual(bucket) > Mass{0})) {
                return fail("DA global index membership is inconsistent");
            }
            for (std::size_t kind = 0; kind < indices_.size(); ++kind) {
                const EdgeId owner = desired_owner(bucket_index, kind);
                if (visited[kind][bucket_index] != (owner != kInvalidEdge) ||
                    cold.memberships[kind].owner != owner) {
                    return fail("DA per-item index eligibility is inconsistent");
                }
            }
            if (bucket.prob > Mass{0}) {
                represented[bucket.main] += bucket.prob;
            }
            if (bucket.alias_mass > Mass{0}) {
                represented[bucket.alias] += bucket.alias_mass;
            }
        }
        CompensatedAccumulator<long double> total;
        for (std::size_t item = 0; item < weights_.size(); ++item) {
            const long double expected = static_cast<long double>(weights_[item]) / bucket_unit_;
            const long double tolerance = 1e-10L * std::max(std::abs(expected), 1e-18L);
            if (std::abs(represented[item] - expected) > tolerance) {
                std::ostringstream detail;
                detail.precision(20);
                detail << "DA per-item represented mass does not match its weight: item=" << item
                       << ", expected=" << expected << ", represented=" << represented[item];
                return fail(detail.str());
            }
            total.add(weights_[item]);
        }
        if (std::abs(total.value() - total_weight_.value()) >
            1e-12L * std::max(std::abs(total.value()), 1e-30L)) {
            return fail("DA total weight is inconsistent");
        }
        return true;
    }

private:
    using Mass = MassType;
    using Position = std::uint32_t;
    static constexpr Position kNoPosition = std::numeric_limits<Position>::max();
    enum class GlobalIndex { Active, Empty, FreeAlias };
    enum ItemIndexKind : std::size_t { MainPositive, AliasPositive, MainCapacity, AliasCapacity };

    template <typename Value>
    struct CompensatedAccumulator {
        Value sum = Value{0};
        Value correction = Value{0};

        void add(Value value) {
            const Value updated = sum + value;
            correction += std::abs(sum) >= std::abs(value)
                              ? (sum - updated) + value
                              : (value - updated) + sum;
            sum = updated;
        }

        Value value() const {
            return sum + correction;
        }
    };

    using Accumulator = CompensatedAccumulator<Mass>;

    struct BucketHot {
        EdgeId main = kInvalidEdge;
        EdgeId alias = kInvalidEdge;
        Mass prob = Mass{0};
        Mass alias_mass = Mass{0};
    };

    struct Membership {
        EdgeId owner = kInvalidEdge;
        Position node = kNoPosition;
    };

    struct BucketCold {
        std::array<Membership, 4> memberships{};
        Position active = kNoPosition;
        Position empty = kNoPosition;
        Position free_alias = kNoPosition;
    };

    struct IndexNode {
        Position bucket = kNoPosition;
        Position previous = kNoPosition;
        Position next = kNoPosition;
    };

    struct ItemIndex {
        std::vector<Position> heads;
        std::vector<IndexNode> nodes;
        std::vector<Position> free_nodes;
    };

    std::vector<BucketHot> hot_;
    std::vector<BucketCold> cold_;
    std::vector<Position> active_buckets_;
    std::vector<Position> empty_buckets_;
    std::vector<Position> free_alias_buckets_;
    std::array<ItemIndex, 4> indices_;
    std::vector<Probability> weights_;
    std::vector<Accumulator> represented_mass_;
    Accumulator total_weight_;
    Mass bucket_unit_ = Mass{1};
    RandomSource rng_{};
    std::size_t rebuild_count_ = 0;
    std::uint64_t attempt_counters_ = 0;
    std::uint64_t success_counters_ = 0;
    std::uint64_t reject_counters_ = 0;
    DaDiagnostics* diagnostics_ = nullptr;

    static Mass residual(const BucketHot& bucket) {
        if constexpr (std::numeric_limits<Mass>::digits == std::numeric_limits<double>::digits) {
            const Mass larger = std::max(bucket.prob, bucket.alias_mass);
            const Mass smaller = std::min(bucket.prob, bucket.alias_mass);
            return std::max(Mass{0}, (Mass{1} - larger) - smaller);
        }
        return std::max(Mass{0}, Mass{1} - (bucket.prob + bucket.alias_mass));
    }

    static Position& global_position(BucketCold& bucket, GlobalIndex kind) {
        if (kind == GlobalIndex::Active) {
            return bucket.active;
        }
        return kind == GlobalIndex::Empty ? bucket.empty : bucket.free_alias;
    }

    static Position global_position(const BucketCold& bucket, GlobalIndex kind) {
        if (kind == GlobalIndex::Active) {
            return bucket.active;
        }
        return kind == GlobalIndex::Empty ? bucket.empty : bucket.free_alias;
    }

    static Position checked_position(std::size_t value) {
        if (value >= kNoPosition) {
            throw std::length_error("DA bin or index capacity exceeds 32-bit identifiers");
        }
        return static_cast<Position>(value);
    }

    void sync_global(Position bucket_index, std::vector<Position>& bins,
                     GlobalIndex kind, bool eligible) {
        Position& position = global_position(cold_[bucket_index], kind);
        if (eligible && position == kNoPosition) {
            position = checked_position(bins.size());
            bins.push_back(bucket_index);
        } else if (!eligible && position != kNoPosition) {
            const Position last = bins.back();
            bins[position] = last;
            global_position(cold_[last], kind) = position;
            bins.pop_back();
            position = kNoPosition;
        }
    }

    EdgeId desired_owner(std::size_t bucket_index, std::size_t kind) const {
        const auto& bucket = hot_[bucket_index];
        if (kind == MainPositive) {
            return bucket.prob > Mass{0} ? bucket.main : kInvalidEdge;
        }
        if (kind == AliasPositive) {
            return bucket.alias_mass > Mass{0} ? bucket.alias : kInvalidEdge;
        }
        if (residual(bucket) <= Mass{0}) {
            return kInvalidEdge;
        }
        if constexpr (std::numeric_limits<Mass>::digits == std::numeric_limits<double>::digits) {
            if (kind == MainCapacity) {
                return Mass{1} - bucket.alias_mass > bucket.prob ? bucket.main : kInvalidEdge;
            }
            return bucket.alias_mass > Mass{0} && Mass{1} - bucket.prob > bucket.alias_mass
                       ? bucket.alias : kInvalidEdge;
        }
        if (kind == MainCapacity) {
            return bucket.main;
        }
        return bucket.alias_mass > Mass{0} ? bucket.alias : kInvalidEdge;
    }

    void sync_item(Position bucket_index, std::size_t kind, EdgeId owner) {
        auto& index = indices_[kind];
        auto& membership = cold_[bucket_index].memberships[kind];
        if (membership.owner == owner) {
            return;
        }
        if (membership.owner != kInvalidEdge) {
            const Position node_id = membership.node;
            const IndexNode node = index.nodes[node_id];
            if (node.previous == kNoPosition) {
                index.heads[membership.owner] = node.next;
            } else {
                index.nodes[node.previous].next = node.next;
            }
            if (node.next != kNoPosition) {
                index.nodes[node.next].previous = node.previous;
            }
            index.free_nodes.push_back(node_id);
            membership = Membership{};
        }
        if (owner != kInvalidEdge) {
            Position node_id;
            if (index.free_nodes.empty()) {
                node_id = checked_position(index.nodes.size());
                index.nodes.push_back(IndexNode{});
            } else {
                node_id = index.free_nodes.back();
                index.free_nodes.pop_back();
            }
            const Position next = index.heads[owner];
            index.nodes[node_id] = IndexNode{bucket_index, kNoPosition, next};
            if (next != kNoPosition) {
                index.nodes[next].previous = node_id;
            }
            index.heads[owner] = node_id;
            membership = Membership{owner, node_id};
        }
    }

    void maintain(Position bucket_index) {
        auto& bucket = hot_[bucket_index];
        if (bucket.alias_mass == Mass{0}) {
            bucket.alias = kInvalidEdge;
        }
        const bool active = bucket.prob + bucket.alias_mass > Mass{0};
        if (!active) {
            bucket.main = kInvalidEdge;
            bucket.alias = kInvalidEdge;
        }
        for (std::size_t kind = 0; kind < indices_.size(); ++kind) {
            sync_item(bucket_index, kind, active ? desired_owner(bucket_index, kind) : kInvalidEdge);
        }
        sync_global(bucket_index, active_buckets_, GlobalIndex::Active, active);
        sync_global(bucket_index, empty_buckets_, GlobalIndex::Empty, !active);
        sync_global(bucket_index, free_alias_buckets_, GlobalIndex::FreeAlias,
                    active && bucket.alias == kInvalidEdge && residual(bucket) > Mass{0});
    }

    Position first_bucket(EdgeId item, std::size_t kind) const {
        const auto& index = indices_[kind];
        const Position head = index.heads[item];
        return head == kNoPosition ? kNoPosition : index.nodes[head].bucket;
    }

    bool positive_portions_empty(EdgeId item) const {
        return first_bucket(item, MainPositive) == kNoPosition && first_bucket(item, AliasPositive) == kNoPosition;
    }

    void record_adjustment() {
        if (diagnostics_) {
            diagnostics_->record_adjustment();
        }
    }

    void track_portion(EdgeId item, Mass previous, Mass next) {
        if constexpr (std::numeric_limits<Mass>::digits == std::numeric_limits<double>::digits) {
            represented_mass_[item].add(-previous);
            represented_mass_[item].add(next);
        }
    }

    bool fill(Position bucket_index, EdgeId item, bool alias_slot, Mass& remaining) {
        auto& bucket = hot_[bucket_index];
        Mass& portion = alias_slot ? bucket.alias_mass : bucket.prob;
        const Mass previous = portion;
        const Mass other = alias_slot ? bucket.prob : bucket.alias_mass;
        if constexpr (std::numeric_limits<Mass>::digits == std::numeric_limits<double>::digits) {
            const Mass limit = Mass{1} - other;
            const Mass capacity = std::max(Mass{0}, limit - portion);
            const Mass take = std::min(remaining, capacity);
            Mass next_portion = take == capacity ? limit : portion + take;
            Mass added = next_portion - portion;
            if (added > remaining) {
                next_portion = std::nextafter(next_portion, portion);
                added = next_portion - portion;
            }
            if (added <= Mass{0}) {
                return false;
            }
            portion = next_portion;
            remaining = added == remaining ? Mass{0} : remaining - added;
        } else {
            const Mass capacity = residual(bucket);
            const Mass take = std::min(remaining, capacity);
            portion = take == capacity ? Mass{1} - other : portion + take;
            remaining = take == remaining ? Mass{0} : remaining - take;
        }
        if (alias_slot) {
            bucket.alias = item;
        } else {
            bucket.main = item;
        }
        track_portion(item, previous, portion);
        record_adjustment();
        maintain(bucket_index);
        return true;
    }

    void add_mass(EdgeId item, Mass remaining) {
        for (const std::size_t kind : {AliasCapacity, MainCapacity}) {
            while (remaining > Mass{0}) {
                const Position bucket_index = first_bucket(item, kind);
                if (bucket_index == kNoPosition) {
                    break;
                }
                if (!fill(bucket_index, item, kind == AliasCapacity, remaining)) {
                    break;
                }
            }
        }
        while (remaining > Mass{0} && !free_alias_buckets_.empty()) {
            if (!fill(free_alias_buckets_.back(), item, true, remaining)) {
                throw std::logic_error("DA free alias capacity is not representable");
            }
        }
        while (remaining > Mass{0}) {
            Position bucket_index;
            if (empty_buckets_.empty()) {
                bucket_index = checked_position(hot_.size());
                hot_.push_back(BucketHot{});
                cold_.push_back(BucketCold{});
            } else {
                bucket_index = empty_buckets_.back();
            }
            const Mass take = std::min(remaining, Mass{1});
            hot_[bucket_index] = BucketHot{item, kInvalidEdge, take, Mass{0}};
            track_portion(item, Mass{0}, take);
            remaining = take == remaining ? Mass{0} : remaining - take;
            record_adjustment();
            maintain(bucket_index);
        }
    }

    void remove_mass(EdgeId item, Mass remaining, bool remove_all) {
        const Mass requested = remaining;
        for (const std::size_t kind : {AliasPositive, MainPositive}) {
            while (remaining > Mass{0} || remove_all) {
                const Position bucket_index = first_bucket(item, kind);
                if (bucket_index == kNoPosition) {
                    break;
                }
                auto& bucket = hot_[bucket_index];
                Mass& portion = kind == AliasPositive ? bucket.alias_mass : bucket.prob;
                const Mass previous = portion;
                const Mass take = remove_all ? portion : std::min(remaining, portion);
                portion = take == portion ? Mass{0} : portion - take;
                track_portion(item, previous, portion);
                remaining = take >= remaining ? Mass{0} : remaining - take;
                record_adjustment();
                maintain(bucket_index);
            }
        }
        if (!remove_all && remaining > Mass(1e-12L) * std::max(requested, Mass(1e-30L))) {
            throw std::logic_error("DA removal exceeds the represented item mass");
        }
        if constexpr (std::numeric_limits<Mass>::digits == std::numeric_limits<double>::digits) {
            if (remove_all) represented_mass_[item] = Accumulator{};
        }
    }

    void initialize(const std::vector<Probability>& weights) {
        checked_position(weights.size());
        Accumulator total;
        for (const Probability weight : weights) {
            if (!std::isfinite(weight) || weight < 0.0) {
                throw std::invalid_argument("DA weights must be finite and nonnegative");
            }
            total.add(weight);
        }
        if (!std::isfinite(total.value())) {
            throw std::overflow_error("DA total weight exceeds the selected precision");
        }
        const Mass unit = total.value() > Mass{0} && !weights.empty()
                              ? total.value() / static_cast<Mass>(weights.size())
                              : Mass{1};
        if (!std::isfinite(unit) || unit <= Mass{0}) {
            throw std::range_error("DA normalization unit is not representable in the selected precision");
        }
        for (const Probability weight : weights) {
            const Mass scaled = static_cast<Mass>(weight) / unit;
            if (!std::isfinite(scaled) || (weight > 0.0 && scaled == Mass{0})) {
                throw std::range_error("DA normalized weight is not representable in the selected precision");
            }
        }
        weights_ = weights;
        if constexpr (std::numeric_limits<Mass>::digits == std::numeric_limits<double>::digits) {
            represented_mass_.assign(weights.size(), Accumulator{});
        }
        total_weight_ = total;
        hot_.clear();
        cold_.clear();
        active_buckets_.clear();
        empty_buckets_.clear();
        free_alias_buckets_.clear();
        for (auto& index : indices_) {
            index.heads.assign(weights.size(), kNoPosition);
            index.nodes.clear();
            index.free_nodes.clear();
        }
        bucket_unit_ = unit;
        hot_.reserve(weights.size());
        cold_.reserve(weights.size());
        active_buckets_.reserve(weights.size());
        empty_buckets_.reserve(weights.size());
        if (total.value() <= Mass{0}) {
            hot_.resize(weights.size());
            cold_.resize(weights.size());
            for (std::size_t bucket_index = 0; bucket_index < weights.size(); ++bucket_index) {
                maintain(static_cast<Position>(bucket_index));
            }
            return;
        }
        std::vector<Mass> scaled(weights.size());
        std::vector<Position> small;
        std::vector<Position> large;
        for (std::size_t item = 0; item < weights.size(); ++item) {
            scaled[item] = static_cast<Mass>(weights[item]) / bucket_unit_;
            (scaled[item] < Mass{1} ? small : large).push_back(static_cast<Position>(item));
            hot_.push_back(BucketHot{static_cast<EdgeId>(item), kInvalidEdge, Mass{1}, Mass{0}});
            cold_.push_back(BucketCold{});
        }
        while (!small.empty() && !large.empty()) {
            const Position small_item = small.back();
            small.pop_back();
            const Position large_item = large.back();
            large.pop_back();
            hot_[small_item].prob = std::clamp(scaled[small_item], Mass{0}, Mass{1});
            hot_[small_item].alias = large_item;
            hot_[small_item].alias_mass = Mass{1} - hot_[small_item].prob;
            scaled[large_item] -= hot_[small_item].alias_mass;
            (scaled[large_item] < Mass{1} ? small : large).push_back(large_item);
        }
        for (std::size_t bucket_index = 0; bucket_index < hot_.size(); ++bucket_index) {
            const auto& bucket = hot_[bucket_index];
            if (bucket.prob > Mass{0}) track_portion(bucket.main, Mass{0}, bucket.prob);
            if (bucket.alias_mass > Mass{0}) track_portion(bucket.alias, Mass{0}, bucket.alias_mass);
            maintain(static_cast<Position>(bucket_index));
        }
    }
};

using DynamicAliasSampler = BasicDynamicAliasSampler<DynamicAliasDefaultRng>;
using InjectableDynamicAliasSampler = BasicDynamicAliasSampler<RngAdapter>;
