#pragma once

#include <limits>

namespace ATV::cuda::linalg {
namespace {
constexpr int kThreads = 256;
constexpr int kMaxSweeps = 100;
// Stored off-diagonal entries can be annihilated below this relative norm;
// this is an algorithm stop criterion, not a replacement for physical gates.
constexpr double kRelativeTolerance =
    8 * std::numeric_limits<double>::epsilon();
} // namespace
} // namespace ATV::cuda::linalg
