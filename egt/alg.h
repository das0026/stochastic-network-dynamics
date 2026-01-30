#pragma once

#include "argument.hpp"
#include "simulationState.hpp"
#include "samplers/samplingBaseline.hpp"
#include "samplers/samplingDynamicAlias.hpp"
#include "statsCollector.hpp"

// High-level entry points for the simulation lifecycle.
void initialize_simulation(const SimulationConfig& config, SimulationState& state, StatsCollector& stats);
void run_event_loop(const SimulationConfig& config, SimulationState& state, ISampler& sampler, StatsCollector& stats);
void run_event_loop_naive(const SimulationConfig& config, SimulationState& state, StatsCollector& stats);
