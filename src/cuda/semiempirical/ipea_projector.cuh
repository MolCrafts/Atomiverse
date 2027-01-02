/// @file cuda/semiempirical/ipea_projector.cuh
/// @brief Trace-correcting purification for an isolated, filled valence band.
#pragma once
#ifndef ATV_GPU_HIP
#include "atomiverse/cuda/device/blas_error.cuh"
#include "atomiverse/cuda/device/graph_ring.cuh"
#include "atomiverse/cuda/device/launch.cuh"
#include <algorithm>

namespace ATV::cuda::semiempirical::internal
{
namespace
{
// Niklasson, Phys. Rev. B 66, 155115 (2002). All decisions belong to
// the current Hamiltonian, including whether the thermal solver is needed.
struct Purification
{
    double radius, trace, gap;
    int failed;
    int steps;
    unsigned long long squares;
    bool accepted, predictor;

    // Near an integer trace its rounding error can repeatedly select
    // the same polynomial. Alternate there so that every two steps
    // contract the errors at both ends of the spectrum quadratically.
    __device__ bool lower(int pairs) const { return fabs(trace - pairs) < 1e-7 ? steps % 2 == 0 : trace > pairs; }
};
using Column = ::cuda::std::array<double, 2>;
using ColumnSum = cub::BlockReduce<Column, kDefaultBlock>;

// Compress the high-energy virtual spectrum without changing eigenvectors.
// A shift below the spectrum makes the inverse positive definite. If a
// deep level crosses -2 Hartree the graph uses the unshifted eigensolver.
__global__ void shift_diagonal(int n, const double* h, double* shifted)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n * n)
        shifted[k] = h[k] + (k % (n + 1) == 0 ? 2. : 0.);
}

__global__ void bound_spectrum(int n, const double* h, Purification* state)
{
    const int row = blockIdx.x;
    double norm = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        norm += fabs(h[row * n + j]);
    using Sum = cub::BlockReduce<double, kDefaultBlock>;
    __shared__ Sum::TempStorage tmp;
    norm = Sum(tmp).Sum(norm);
    if (!threadIdx.x)
        atomic_max_nonneg(&state->radius, norm);
}

__global__ void seed_projector(int n, const double* h, double* d, Purification* state, cudaGraphConditionalHandle again)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n * n)
        return;
    const double r = state->radius;
    const bool diagonal = k % (n + 1) == 0;
    const int i = k % n;
    const int j = k / n;
    d[k] = r > 0 ? h[i >= j ? k : j + i * n] / r : 0.;
    if (diagonal)
        atomicAdd(&state->trace, d[k]);
    if (!k)
        cudaGraphSetConditional(again, !state->failed && r > 0 && isfinite(r));
}

// Read the lower triangle of D^2 and reflect it. D is symmetric by
// construction, so both halves can be updated in place.
__global__ void project_step(int n, int pairs, const Purification* state, double* d, const double* square, Column* sums)
{
    const int j = blockIdx.x;
    const bool lower = state->lower(pairs);
    Column local{};
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const int k = i + j * n;
        const double x = d[k];
        const double y = square[i >= j ? k : j + i * n];
        local[1] += (x - y) * (x - y);
        d[k] = lower ? y : 2 * x - y;
        if (i == j)
            local[0] = d[k];
    }
    __shared__ ColumnSum::TempStorage tmp;
    auto sum = ColumnSum(tmp).Reduce(local, SumComponents<double, 2>{});
    if (!threadIdx.x)
        sums[j] = sum;
}

// The monotone polynomial maps the gap to almost (0,1). Map an inner
// interval back through each square and the inverse shift. Since
// |lambda - lambda^2| <= ||D - D^2||_F, this interval excludes every level.
__device__ double gap_bound(const Purification& state, double defect)
{
    constexpr double margin = 1e-10;
    double lo = 0.5 * (1 - sqrt(1 - 4 * defect)) + margin;
    double hi = 1 - lo;
    for (int i = state.steps - 1; i >= 0; --i)
    {
        if ((state.squares >> i) & 1ULL)
        {
            lo = sqrt(lo + margin);
            hi = sqrt(hi - margin);
        }
        else
        {
            lo = 1 - sqrt(1 - lo - margin);
            hi = 1 - sqrt(1 - hi + margin);
        }
    }
    return (1 / lo - 1 / hi) / state.radius;
}

__global__ void check_projector(int n, int pairs, double width, Purification* state, const Column* sums,
                                const double* previous_residual, cudaGraphConditionalHandle again)
{
    Column local{};
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        local = SumComponents<double, 2>{}(local, sums[i]);
    __shared__ ColumnSum::TempStorage tmp;
    const auto sum = ColumnSum(tmp).Reduce(local, SumComponents<double, 2>{});
    if (threadIdx.x)
        return;
    // Test the input to the just-completed polynomial. Its last square
    // changes the projector by at most the Frobenius defect.
    const bool done = sum[1] < 4e-26 && fabs(state->trace - pairs) < 1e-10;
    // Bound the rank error before inverting the polynomial. Intermediate
    // iterates can separate the gap more tightly than a saturated square.
    const double defect = sqrt(sum[1]);
    if (fabs(state->trace - pairs) + 2 * sqrt(double(n)) * defect < .5)
        state->gap = fmax(state->gap, gap_bound(*state, defect));
    if (done)
    {
        // At fixed electron count sum(holes) = sum(particles). Every
        // hole-particle product <= exp(-gap/kT), so the squared Frobenius
        // error of replacing the thermal projector by D is bounded by
        // n exp(-gap/kT). Only a density satisfying the idempotency
        // accuracy can contribute to a converged energy difference.
        const double error2 = n * exp(-state->gap / width);
        // Inexact fixed-point iteration: a predictor for mixing alone
        // may use up to one millionth of the previous shell residual.
        const double budget = fmin(1e-8, 1e-6 * *previous_residual);
        state->predictor = error2 >= 4e-26 && error2 < budget * budget;
        state->accepted = error2 < 4e-26 || state->predictor;
    }
    if (state->lower(pairs))
        state->squares |= 1ULL << state->steps;
    state->trace = sum[0];
    ++state->steps;
    cudaGraphSetConditional(again, !done && isfinite(sum[1]) && state->steps < 48);
}

__global__ void select_spectrum(int n, const Purification* state, double* occupations, double* entropy, bool* predictor,
                                int* thermal_steps, cudaGraphConditionalHandle diagonalize)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // D D^T = D. In the projector representation all n columns enter
    // with weight two, including the columns in its null space.
    if (i < n)
        occupations[i] = 2.;
    if (!i)
    {
        *entropy = 0.;
        *predictor = state->predictor;
        // Count full solves over this SCC loop. An intervening successful
        // projector need not invalidate a prior thermal solve.
        if (!state->accepted)
            ++*thermal_steps;
        cudaGraphSetConditional(diagonalize, !state->accepted);
    }
}
} // namespace

class IpeaProjector
{
  public:
    IpeaProjector() = default;
    IpeaProjector(const IpeaProjector&) = delete;
    IpeaProjector& operator=(const IpeaProjector&) = delete;
    ~IpeaProjector()
    {
        if (blas_)
            cublasDestroy(blas_);
        if (side_)
            cudaStreamDestroy(side_);
    }
    void prepare(int pairs, Purification* state, Column* sums, void* workspace, size_t bytes)
    {
        pairs_ = pairs;
        state_ = state;
        sums_ = sums;
        ATV_CUDA_CHECK(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));
        check_blas(cublasCreate(&blas_));
        check_blas(cublasSetStream(blas_, side_));
        check_blas(cublasSetWorkspace(blas_, workspace, bytes));
    }
    template <class Invert, class Transform, class Solve>
    void record(cudaStream_t stream, cublasHandle_t main, int n, double width, const double* h, double* d,
                double* square, double* inverse, double* occupations, double* entropy, Invert invert,
                Transform transform, Solve solve, const double* previous_residual, bool* predictor,
                int* thermal_steps) const
    {
        auto* state = state_;
        auto* sums = sums_;
        ATV_CUDA_CHECK(cudaMemsetAsync(state, 0, sizeof(Purification), stream));
        const double one = 1., zero = 0.;
        shift_diagonal<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(n, h, inverse);
        invert(&state->failed);
        // square now holds the inverse transpose of the Cholesky factor.
        check_blas(cublasDgemm(main, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, square, n, square, n, &zero, inverse, n));
        bound_spectrum<<<n, kDefaultBlock, 0, stream>>>(n, inverse, state);
        graph_capture::splice_conditional(
            stream, side_, cudaGraphCondTypeWhile,
            [&](auto again) {
                seed_projector<<<grid_size(n * n), kDefaultBlock, 0, stream>>>(n, inverse, d, state, again);
            },
            [&](auto side, auto again) {
                // Form the lower triangle in panels. A full square would
                // compute both orientations of every off-diagonal block.
                constexpr int panel = 192;
                for (int j = 0; j < n; j += panel)
                    check_blas(cublasDgemm(blas_, CUBLAS_OP_N, CUBLAS_OP_T, n - j, std::min(panel, n - j), n, &one,
                                           d + j, n, d + j, n, &zero, square + j * (n + 1), n));
                project_step<<<n, kDefaultBlock, 0, side>>>(n, pairs_, state, d, square, sums);
                check_projector<<<1, kDefaultBlock, 0, side>>>(n, pairs_, width, state, sums, previous_residual, again);
            });
        // Transform the projector to AO columns. The conditional solver
        // replaces these columns with orbitals if the bound failed.
        transform();
        graph_capture::splice_conditional(
            stream, side_, cudaGraphCondTypeIf,
            [&](auto diagonalize) {
                select_spectrum<<<grid_size(n), kDefaultBlock, 0, stream>>>(n, state, occupations, entropy, predictor,
                                                                            thermal_steps, diagonalize);
            },
            [&](auto side, auto) { solve(side, blas_); });
        ATV_CUDA_CHECK(cudaGetLastError());
    }

  private:
    cudaStream_t side_{};
    cublasHandle_t blas_{};
    int pairs_{};
    Purification* state_{};
    Column* sums_{};
};
} // namespace ATV::cuda::semiempirical::internal
#endif

#ifdef ATV_GPU_HIP
namespace ATV::cuda::semiempirical::internal
{
class IpeaProjector
{
};
} // namespace ATV::cuda::semiempirical::internal
#endif
