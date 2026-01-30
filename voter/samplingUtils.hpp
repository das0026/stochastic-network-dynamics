#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "egt/IOcontroller.hpp"
#include "egt/argument.hpp"
#include "samplers/baseTypes.hpp"
#include "samplers/random.hpp"

inline std::vector<double> build_base_probs(const GraphInput& graph,
                                            EdgeProbMode mode,
                                            double beta_factor,
                                            double power_alpha = 2.0) {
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
        // Sample each edge weight from a power-law distribution on (0,1], then scale by beta_factor.
        std::vector<double> samples(graph.edges.size(), 1.0);
        for (std::size_t i = 0; i < graph.edges.size(); ++i) {
            const double u = Random::uniform_close_open(); // (0,1)
            const double val = std::pow(u, -1.0 / std::max(1e-9, power_alpha)); // heavy tail toward larger values
            samples[i] = val;
        }
        const double max_sample = *std::max_element(samples.begin(), samples.end());
        const double scale = max_sample > 0.0 ? (beta_factor / max_sample) : beta_factor;
        for (std::size_t i = 0; i < samples.size(); ++i) {
            probs[i] = std::clamp(samples[i] * scale, 1e-12, 1.0);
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

inline void rebuild_incoming(const GraphInput& graph, std::vector<std::vector<EdgeId>>& incoming) {
    incoming.assign(graph.node_count, {});
    for (std::size_t idx = 0; idx < graph.edges.size(); ++idx) {
        const NodeId dst = graph.edges[idx].second;
        if (dst < incoming.size()) {
            incoming[dst].push_back(static_cast<EdgeId>(idx));
        }
    }
}

inline void rebuild_sampling_arrays(const SimulationConfig& config,
                                    const GraphInput& graph,
                                    std::vector<double>& proposal_weights,
                                    std::vector<double>& adopt_probs,
                                    std::vector<double>& sampler_weights) {
    proposal_weights = build_base_probs(graph, config.edge_prob_mode, config.edge_prob_beta, config.power_alpha);
    adopt_probs.resize(proposal_weights.size());
    sampler_weights.resize(proposal_weights.size());
    for (std::size_t i = 0; i < proposal_weights.size(); ++i) {
        double adopt = std::clamp(proposal_weights[i] * config.voter_update_prob, 0.0, 1.0);
        if (adopt <= 0.0) {
            adopt = 1e-12;
        }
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
                                   ISampler* sampler) {
    rebuild_sampling_arrays(config, graph, proposal_weights, adopt_probs, sampler_weights);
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
