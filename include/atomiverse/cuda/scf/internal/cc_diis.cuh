/// @file cuda/scf/internal/cc_diis.cuh
/// @brief Grid-wide eight-vector CC amplitude DIIS with chronological retries.
#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <atomiverse/cuda/device/error.cuh>
#include <cmath>
#if CUDART_VERSION >= 12040
#include <atomiverse/cuda/device/compat/cub/block/block_reduce.cuh>

namespace ATV::cuda::scf::internal
{

struct CcDiis
{
    int count, history;
    double gram[64], row[8], weights[9];
    int overflow;
};

// Only the newly overwritten slot changes. Block sums share one atomic
// update per dot product, and the solve mirrors the completed row.
static __global__ void gram_row(CcDiis* state, int size, const double* errors)
{
    int j = blockIdx.y;
    if (j > state->count)
        return;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    using Sum = cub::BlockReduce<double, 256>;
    __shared__ Sum::TempStorage tmp;
    double product = p < size ? errors[(state->count % 8) * size + p] * errors[j * size + p] : 0.;
    double sum = Sum(tmp).Sum(product);
    if (!threadIdx.x)
        atomicAdd(&state->row[j], sum);
}

// Retry singular systems locally. Overflow during parallel application
// invalidates the entire candidate, including otherwise finite blocks.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel over the retries of a small dense system
static __global__ void solve_weights(CcDiis* state, int depth, bool first, cudaGraphConditionalHandle retry)
{
    cudaGraphSetConditional(retry, 0);
    if (first)
    {
        int slot = state->count % 8;
        for (int i = 0; i < 8; ++i)
        {
            state->gram[slot * 8 + i] = state->gram[i * 8 + slot] = state->row[i];
            state->row[i] = 0;
        }
        state->history = min(depth, state->history + 1);
    }
    else if (state->overflow)
    {
        if (state->history == 1)
            return; // Preserve failure of the newest vector.
        --state->history;
    }
    else
    {
        return;
    }
    state->overflow = 0;
    const double* gram = state->gram;
    double* weights = state->weights;
    for (int m = state->history; m > 0; --m)
    {
        const int start = (state->count + 1 - m) % 8;
        bool failed = false;
        double a[9][10]{};
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j < m; ++j)
            {
                a[i][j] = gram[((start + i) % 8) * 8 + (start + j) % 8];
                if (!isfinite(a[i][j]))
                    failed = true;
            }
            a[i][m] = a[m][i] = -1;
        }
        a[m][m + 1] = -1;
        if (m == 1)
        {
            weights[0] = 1;
            failed = false;
        }
        else
        {
            for (int k = 0; k <= m && !failed; ++k)
            {
                int pivot = k;
                for (int i = k + 1; i <= m; ++i)
                {
                    if (fabs(a[i][k]) > fabs(a[pivot][k]))
                        pivot = i;
                }
                if (!isfinite(a[pivot][k]) || a[pivot][k] == 0)
                {
                    failed = true;
                    break;
                }
                for (int j = k; j <= m + 1; ++j)
                {
                    double tmp = a[pivot][j];
                    a[pivot][j] = a[k][j];
                    a[k][j] = tmp;
                }
                for (int i = k + 1; i <= m; ++i)
                {
                    double f = a[i][k] / a[k][k];
                    for (int j = k + 1; j <= m + 1; ++j)
                        a[i][j] -= f * a[k][j];
                }
            }
            for (int i = m; i >= 0 && !failed; --i)
            {
                double b = a[i][m + 1];
                for (int j = i + 1; j <= m; ++j)
                    b -= a[i][j] * weights[j];
                weights[i] = b / a[i][i];
                if (!isfinite(weights[i]))
                    failed = true;
            }
        }

        if (!failed)
        {
            state->history = m;
            cudaGraphSetConditional(retry, 1);
            return;
        }
    }
    state->history = 0;
}

static __global__ void apply_weights(CcDiis* state, int size, const double* history, double* t)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= size)
        return;
    int m = state->history;
    int start = (state->count + 1 - m) % 8;
    double sum = 0;
    for (int i = 0; i < m; ++i)
        sum += state->weights[i] * history[((start + i) % 8) * size + p];
    t[p] = sum;
    if (!isfinite(sum))
        atomicExch(&state->overflow, 1);
}

/// @brief Extrapolate `t` from the last `depth` amplitude vectors (1 to 8) of the eight-slot ring.
inline void mix_amplitudes(CcDiis* state, int depth, int size, const double* errors, const double* history, double* t,
                           cudaStream_t stream)
{
    const int blocks = (size + 255) / 256;
    gram_row<<<dim3(blocks, 8), 256, 0, stream>>>(state, size, errors);
    // As in the plane-wave Davidson sweep, insert a nested WHILE between
    // two captures of the outer iteration. Reset its handle on every entry.
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    cudaGraph_t outer = nullptr;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &outer));
    cudaGraphConditionalHandle retry = 0;
    ATV_CUDA_CHECK(cudaGraphConditionalHandleCreate(&retry, outer, 0, cudaGraphCondAssignDefault));
    solve_weights<<<1, 1, 0, stream>>>(state, depth, true, retry);
    const cudaGraphNode_t* tails = nullptr;
    size_t count = 0;
    ATV_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &tails, nullptr, &count));
    // The scalar solve is the sole predecessor on this stream.
    cudaGraphNode_t solve = tails[0];
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &outer));
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    params.conditional.handle = retry;
    cudaGraphNode_t node = nullptr;
    ATV_CUDA_CHECK(cudaGraphAddNode(&node, outer, &solve, nullptr, 1, &params));
    cudaGraph_t body = params.conditional.phGraph_out[0];
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    apply_weights<<<blocks, 256, 0, stream>>>(state, size, history, t);
    solve_weights<<<1, 1, 0, stream>>>(state, depth, false, retry);
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &body));
    ATV_CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, outer, &node, nullptr, 1, cudaStreamCaptureModeThreadLocal));
}
} // namespace ATV::cuda::scf::internal
#endif
