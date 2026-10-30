#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "egt/IOcontroller.hpp"
#include "egt/argument.hpp"
#include "samplers/baseTypes.hpp"
#include "samplers/random.hpp"
#include "voter/randomStreams.hpp"

template <typename RandomSource>
inline std::vector<double> build_base_probs(const GraphInput& graph,
                                            EdgeProbMode mode,
                                            double beta_factor,
                                            double power_alpha,
                                            bool probability_weights,
                                            RandomSource& rng) {
    std::vector<double> probs(graph.edges.size(), 1.0);
    if (graph.edges.empty()) {
        return probs;
    }
    if (mode == EdgeProbMode::Uniform) {
        const double base = std::clamp(beta_factor, 0.0, 1.0);
        std::fill(probs.begin(), probs.end(), base);
        return probs;
    }
    if (mode == EdgeProbMode::PowerLaw) {
        if (!std::isfinite(power_alpha) || power_alpha <= 1.0) {
            throw std::invalid_argument("Voter power-alpha must be a finite density exponent greater than 1");
        }
        constexpr double minimum_weight = 1e-6;
        constexpr double maximum_weight = 1e6;
        const double exponent = 1.0 - power_alpha;
        const double lower_power = std::pow(minimum_weight, exponent);
        const double upper_power = std::pow(maximum_weight, exponent);
        if (!std::isfinite(lower_power) || !std::isfinite(upper_power)
            || upper_power <= 0.0 || lower_power <= upper_power) {
            throw std::invalid_argument("Voter power-alpha is not representable over the initial weight interval");
        }
        std::vector<double> samples(graph.edges.size(), 1.0);
        for (double& sample : samples) {
            const double draw = rng.uniform_close_open();
            const double value = std::pow(lower_power + (upper_power - lower_power) * draw, 1.0 / exponent);
            if (!std::isfinite(value) || value <= 0.0) {
                throw std::invalid_argument("Voter initial power-law weight is not finite and positive");
            }
            sample = std::max(value, 1e-12);
        }
        const double max_sample = *std::max_element(samples.begin(), samples.end());
        for (std::size_t index = 0; index < samples.size(); ++index) {
            const double scaled = (samples[index] / max_sample) * beta_factor;
            probs[index] = probability_weights ? std::clamp(scaled, 1e-12, 1.0) : scaled;
        }
        return probs;
    }
    std::vector<std::size_t> indeg(graph.node_count, 0);
    for (const auto& edge : graph.edges) {
        const std::size_t dst = static_cast<std::size_t>(edge.second);
        if (dst < indeg.size()) {
            ++indeg[dst];
        }
    }
    for (std::size_t idx = 0; idx < graph.edges.size(); ++idx) {
        const NodeId dst = graph.edges[idx].second;
        const std::size_t deg = dst < indeg.size() ? indeg[dst] : 0;
        const double base = deg > 0 ? 1.0 / static_cast<double>(deg) : 1.0;
        probs[idx] = std::clamp(base * beta_factor, 0.0, 1.0);
    }
    return probs;
}

inline std::vector<double> build_base_probs(const GraphInput& graph,
                                          EdgeProbMode mode,
                                          double beta_factor,
                                          double power_alpha = 3.0,
                                          bool probability_weights = true) {
    Random rng;
    return build_base_probs(graph, mode, beta_factor, power_alpha, probability_weights, rng);
}

inline void rebuild_incoming(const GraphInput& graph, std::vector<std::vector<EdgeId>>& incoming) {
    incoming.assign(graph.node_count, {});
    for (std::size_t idx = 0; idx < graph.edges.size(); ++idx) {
        const NodeId dst = graph.edges[idx].second;
        if (dst < incoming.size()) {
            incoming[dst].push_back(static_cast<EdgeId>(idx));
        }
    }
}

inline void validate_voter_options(const SimulationConfig& config) {
    if (config.voter_weight_mode != "probability" && config.voter_weight_mode != "unbounded") {
        throw std::invalid_argument("voter-weight-mode must be probability or unbounded");
    }
    if (config.voter_sample_timing != "batch" && config.voter_sample_timing != "per-draw") {
        throw std::invalid_argument("voter-sample-timing must be batch or per-draw");
    }
    if (config.voter_workload_mode != "simulation" && config.voter_workload_mode != "fixed") {
        throw std::invalid_argument("voter-workload-mode must be simulation or fixed");
    }
    if (config.voter_execution_mode != "staged" && config.voter_execution_mode != "interleaved") {
        throw std::invalid_argument("voter-execution-mode must be staged or interleaved");
    }
    if (config.voter_workload_mode == "fixed" && config.dynamic_mode != "none" && config.dynamic_mode != "weights") {
        throw std::invalid_argument("fixed Voter workloads support dynamic-mode none or weights");
    }
    if (config.voter_weight_mode == "unbounded") {
        if (config.voter_update_prob != 1.0 || config.edge_prob_beta != 1.0) {
            throw std::invalid_argument("unbounded Voter weights require update-prob=1 and edge-prob-beta=1");
        }
        if (config.sampler_backend == SamplerBackend::RejectionNaive) {
            throw std::invalid_argument("rejection-naive requires probability weights; choose a weighted sampler");
        }
        if (config.dynamic_mode != "none" && config.dynamic_mode != "weights") {
            throw std::invalid_argument("unbounded Voter weights support dynamic-mode none or weights");
        }
        if (!std::isfinite(config.dynamic_weight_range) || config.dynamic_weight_range < 0.0
                || config.dynamic_weight_range >= 1.0) {
            throw std::invalid_argument("unbounded Voter weights require 0 <= dynamic-weight-range < 1");
        }
    }
}

inline double voter_sampling_weight(const SimulationConfig& config, double proposal) {
    if (config.voter_weight_mode == "unbounded") {
        if (!std::isfinite(proposal) || proposal < 0.0) {
            throw std::range_error("Voter sampling weight must be finite and nonnegative");
        }
        return proposal;
    }
    const double adopt = std::clamp(proposal * config.voter_update_prob, 0.0, 1.0);
    return adopt <= 0.0 ? 1e-12 : adopt;
}

inline void rebuild_sampling_arrays(const SimulationConfig& config,
                                    const GraphInput& graph,
                                    std::vector<double>& proposal_weights,
                                    std::vector<double>& adopt_probs,
                                    std::vector<double>& sampler_weights,
                                    voter::RandomStream* initialization_rng = nullptr) {
    proposal_weights = initialization_rng
        ? build_base_probs(graph, config.edge_prob_mode, config.edge_prob_beta, config.power_alpha,
                           config.voter_weight_mode == "probability", *initialization_rng)
        : build_base_probs(graph, config.edge_prob_mode, config.edge_prob_beta, config.power_alpha,
                           config.voter_weight_mode == "probability");
    adopt_probs.resize(proposal_weights.size());
    sampler_weights.resize(proposal_weights.size());
    for (std::size_t i = 0; i < proposal_weights.size(); ++i) {
        const double adopt = voter_sampling_weight(config, proposal_weights[i]);
        adopt_probs[i] = adopt;
        sampler_weights[i] = adopt;
    }
}

inline void rebuild_sampling_state(const SimulationConfig& config,
                                   GraphInput& graph,
                                   std::vector<double>& proposal_weights,
                                   std::vector<double>& adopt_probs,
                                   std::vector<double>& sampler_weights,
                                   std::vector<std::vector<EdgeId>>& incoming,
                                   ISampler* sampler,
                                   voter::RandomStream* initialization_rng = nullptr) {
    rebuild_sampling_arrays(config, graph, proposal_weights, adopt_probs, sampler_weights, initialization_rng);
    rebuild_incoming(graph, incoming);
    if (sampler) {
        sampler->build(sampler_weights);
    }
}

inline EdgeId sample_naive_edge(const GraphInput& graph,
                                const std::vector<std::vector<EdgeId>>& incoming,
                                EdgeProbMode mode) {
    if (graph.edges.empty()) {
        return kInvalidEdge;
    }
    if (mode == EdgeProbMode::SourceInDegreeInverse && !incoming.empty() && graph.node_count > 0) {
        const std::size_t max_attempts = std::max<std::size_t>(graph.node_count * 2, 32);
        for (std::size_t attempt = 0; attempt < max_attempts; ++attempt) {
            const NodeId target = static_cast<NodeId>(Random::uniform_index(graph.node_count));
            if (target >= incoming.size()) {
                continue;
            }
            const auto& edges = incoming[target];
            if (!edges.empty()) {
                const std::size_t choice = Random::uniform_index(edges.size());
                return edges[choice];
            }
        }
        // Fall back to uniform edges if most targets have no incoming edges.
    }
    return static_cast<EdgeId>(Random::uniform_index(graph.edges.size()));
}
