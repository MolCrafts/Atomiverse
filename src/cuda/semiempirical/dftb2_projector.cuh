/// @brief Trace-correcting second-order purification (Niklasson, Phys. Rev. B 66, 155115).
#pragma once
#include "dftb2_scc.cuh"

namespace ATV::cuda::semiempirical::internal::dftb2
{
// Gershgorin bound on the spectrum of X^T H X.
static __global__ void radius(System s)
{
    int j = blockIdx.x;
    double sum = 0;
    for (int i = threadIdx.x; i < s.n; i += threads)
        sum += fabs(s.matrix[j * s.n + i]);
    __shared__ Sum::TempStorage scratch;
    double bound = Sum(scratch).Sum(sum);
    if (!threadIdx.x)
        s.levels[j] = bound;
}

static __global__ void start_projector(System s, cudaGraphConditionalHandle inner)
{
    double bound = 0;
    for (int i = threadIdx.x; i < s.n; i += threads)
        bound = fmax(bound, s.levels[i]);
    __shared__ Sum::TempStorage scratch;
    double largest = Sum(scratch).Reduce(bound, ::cuda::maximum<>{});
    if (!threadIdx.x)
    {
        auto& st = *s.state;
        st.steps = 0;
        st.scale = largest > 0 ? .5 / largest : 0;
        cudaGraphSetConditional(inner, 1);
    }
}

static __global__ void seed(System s)
{
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= s.n * s.n)
        return;
    int i = ij % s.n;
    int j = ij / s.n;
    double h = .5 * (s.matrix[ij] + s.matrix[j + i * s.n]);
    s.coeff[ij] = .5 * static_cast<double>(i == j) - s.state->scale * h;
    if (s.occ == 0 || s.occ == s.n)
        s.coeff[ij] = static_cast<double>(s.occ != 0 && i == j);
}

static __global__ void trace(System s)
{
    double count = 0;
    for (int i = threadIdx.x; i < s.n; i += threads)
        count += s.coeff[i * (s.n + 1)];
    __shared__ Sum::TempStorage scratch;
    double total = Sum(scratch).Sum(count);
    if (!threadIdx.x)
        s.state->trace = total;
}

// X^2 reduces the trace, 2X-X^2 increases it. Alternate near an integer
// trace to avoid amplifying roundoff in the occupied or empty subspace.
static __global__ void correct(System s)
{
    double delta = s.state->trace - s.occ;
    bool lower = fabs(delta) < 1e-12 ? (s.state->steps & 1) != 0 : delta > 0;
    int j = blockIdx.x;
    double worst = 0;
    for (int i = threadIdx.x; i < s.n; i += threads)
    {
        int ij = j * s.n + i;
        double x = s.coeff[ij];
        double square = s.tmp[ij];
        worst = fmax(worst, isfinite(square) ? fabs(x - square) : HUGE_VAL);
        s.coeff[ij] = lower ? square : 2 * x - square;
    }
    __shared__ Sum::TempStorage scratch;
    double error = Sum(scratch).Reduce(worst, ::cuda::maximum<>{});
    if (!threadIdx.x)
        s.levels[j] = error;
}

static __global__ void check_projector(System s, cudaGraphConditionalHandle inner)
{
    double worst = 0;
    for (int i = threadIdx.x; i < s.n; i += threads)
        worst = fmax(worst, s.levels[i]);
    __shared__ Sum::TempStorage scratch;
    double error = Sum(scratch).Reduce(worst, ::cuda::maximum<>{});
    if (!threadIdx.x)
    {
        auto& st = *s.state;
        ++st.steps;
        bool more = error > 1e-14 || fabs(st.trace - s.occ) > 1e-11;
        if (!isfinite(error) || (more && st.steps >= 160))
            st.eigen = 1;
        const bool repeat = more && st.eigen == 0 && st.error == 0 && st.factor == 0;
        cudaGraphSetConditional(inner, static_cast<unsigned>(repeat));
    }
}
} // namespace ATV::cuda::semiempirical::internal::dftb2
