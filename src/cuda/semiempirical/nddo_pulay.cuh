/// @file cuda/semiempirical/nddo_pulay.cuh
/// @brief Six-vector Pulay subspace of one small molecule, solved by one warp.
#pragma once
#include "atomiverse/cuda/device/warp.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

namespace ATV::cuda::semiempirical::internal
{
// One subspace for both spins, as in NDDOSolver.
// The order and restart depend on device state. The HF mixer takes a host
// history size and rejects small nonzero pivots at late SCF iterations.
inline constexpr int pulay_depth = 6;
struct PulayHistory
{
    int count, slot, newest;
    bool restart;
    double gram[pulay_depth][pulay_depth], row[pulay_depth], weights[pulay_depth];
};

// Takes the products of the newest residual from row, and leaves the weights.
// The newest weight follows from sum(w) = 1. The others solve the Gram system
// of the differences to the newest residual, which is positive definite for
// independent residuals and needs no pivot search. Every thread of the block
// must call, and wait before it reads the state again. The first warp works,
// with one lane per element of the system and its right-hand side.
__device__ inline void solve_pulay(PulayHistory& state)
{
    constexpr int order = pulay_depth - 1;
    static_assert(order * (order + 1) <= warp::kSubgroupSize);
    const int lane = threadIdx.x;
    const int slot = state.slot;
    const int count = min(pulay_depth, state.count + 1);
    const auto& gram = state.gram;
    if (lane < count)
    {
        state.gram[lane][slot] = state.gram[slot][lane] = state.row[lane];
        state.row[lane] = 0;
    }
    __syncthreads();
    __shared__ double a[order][order + 1];
    const int i = lane / (order + 1);
    const int j = lane % (order + 1);
    const auto vector = [slot](int k) { return k + static_cast<int>(k >= slot); };
    const bool active = i < count - 1 && (j < count - 1 || j == order);
    double value = 0;
    if (active)
    {
        value = gram[slot][slot] - gram[vector(i)][slot];
        if (j < order)
            value += gram[vector(i)][vector(j)] - gram[slot][vector(j)];
        a[i][j] = value;
    }
    __syncthreads();
    bool restart = false;
#pragma unroll
    for (int k = 0; k < order; ++k)
    {
        if (k >= count - 1)
            break;
        const double pivot = a[k][k];
        if (!(pivot > 1.e-14 * (gram[vector(k)][vector(k)] + gram[slot][slot])))
        {
            restart = true;
            break;
        }
        const double inverse = 1. / pivot;
        if (active)
            value = i == k ? value * inverse : value - a[i][k] * inverse * a[k][j];
        __syncthreads();
        if (active)
            a[i][j] = value;
        __syncthreads();
    }
    if (lane)
        return;
    double rest = 1.;
    for (int k = 0; k < count - 1; ++k)
    {
        state.weights[vector(k)] = a[k][order];
        rest -= a[k][order];
    }
    state.weights[slot] = rest;
    restart |= !isfinite(rest);
    state.newest = slot;
    state.restart = restart;
    state.count = restart ? 1 : count;
    state.slot = restart ? 1 : (slot + 1) % pulay_depth;
    if (restart)
        state.gram[0][0] = state.gram[slot][slot];
}
} // namespace ATV::cuda::semiempirical::internal
