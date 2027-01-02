/// @file cuda/semiempirical/nddo_pulay.cuh
/// @brief Six-vector Pulay subspace of one small molecule, solved by one block.
#pragma once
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
// One lane per column of the bordered system, including the RHS. Every lane of
// the block must call, and wait before it reads the state again.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one elimination over the retries of a small dense system
__device__ inline void solve_pulay(PulayHistory& state)
{
    constexpr int depth = pulay_depth;
    const int slot = state.slot;
    const int count = min(depth, state.count + 1);
    // Keep pivot selection and the singular-subspace restart common to all lanes.
    const int j = threadIdx.x;
    if (j < count)
    {
        state.gram[j][slot] = state.gram[slot][j] = state.row[j];
        state.row[j] = 0;
    }
    __syncthreads();
    __shared__ double a[depth + 1][depth + 2];
    if (j <= count + 1)
    {
        for (int i = 0; i < count; ++i)
            a[i][j] = j < count ? state.gram[i][j] : (j == count ? -1 : 0);
        a[count][j] = j == count ? 0 : -1;
    }
    __syncthreads();
    bool restart = false;
#pragma unroll
    for (int k = 0; k <= depth; ++k)
    {
        if (k > count)
            break;
        int pivot = k;
#pragma unroll
        for (int i = k + 1; i <= depth; ++i)
        {
            if (i <= count && fabs(a[i][k]) > fabs(a[pivot][k]))
                pivot = i;
        }
        const double d = a[pivot][k];
        if (d == 0 || !isfinite(d))
        {
            restart = true;
            break;
        }
        // Leave the pivot column intact as the elimination multipliers.
        // After swapping rows the old row k supplies the pivot-row multiplier.
        if (j > k && j <= count + 1)
        {
            const double v = a[pivot][j];
            a[pivot][j] = a[k][j];
            a[k][j] = v / d;
#pragma unroll
            for (int i = 0; i <= depth; ++i)
            {
                if (i <= count && i != k)
                    a[i][j] -= a[i == pivot ? k : i][k] * a[k][j];
            }
        }
        __syncthreads();
    }
    if (j == 0)
    {
        state.newest = slot;
        for (int k = 0; k < count; ++k)
        {
            state.weights[k] = a[k][count + 1];
            restart |= !isfinite(state.weights[k]);
        }
        state.restart = restart;
        state.count = restart ? 1 : count;
        state.slot = restart ? 1 : (slot + 1) % depth;
        if (restart)
            state.gram[0][0] = state.gram[slot][slot];
    }
}
} // namespace ATV::cuda::semiempirical::internal
