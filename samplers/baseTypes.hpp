#pragma once

#include <cstdint>

// Shared aliases so graph/algorithms/samplers agree on fundamental types.
using NodeId = std::uint32_t;
using EdgeId = std::uint32_t;
using StrategyId = std::uint8_t;
using Probability = double;
