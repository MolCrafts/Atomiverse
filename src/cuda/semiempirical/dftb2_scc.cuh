/// @brief Restricted SCC map and Pulay history, in eV and excess electrons.
#pragma once
#include "atomiverse/cuda/semiempirical/internal/gfn1_residual.cuh"
#include "dftb_molecular_rows.cuh"
#include "scc_coefficients.cuh"
#include <atomiverse/cuda/device/compat/cuda/functional.h>

namespace ATV::cuda::semiempirical::internal::dftb2
{
constexpr int depth = 6;
constexpr int threads = 128;
using Sum = cub::BlockReduce<double, threads>;

struct State
{
    int error, factor, eigen, iterations, count, first;
    int steps;
    double trace, scale;
    double residual, energy, gram[depth][depth], coef[depth + 1];
};

struct System
{
    MolecularRows rows;
    int n, occ;
    const sk::Site* sites;
    const int* owner;
    State* state;
    double *h0, *overlap, *transform, *matrix, *tmp, *coeff, *levels, *density;
    double *out, *history, *diff;
};

static __global__ void initialize(System s, double fraction)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.n * s.n)
        s.transform[i] = static_cast<double>(i % (s.n + 1) == 0);
    if (i < s.rows.atoms)
    {
        s.rows.excess[i] = fraction * s.sites[i].valence;
        s.rows.gamma[i * (s.rows.atoms + 1)] = s.sites[i].hubbard;
    }
}

static __global__ void potential(MolecularRows rows)
{
    int a = blockIdx.x;
    double v = 0;
    for (int b = threadIdx.x; b < rows.atoms; b += threads)
        v += rows.gamma[a * rows.atoms + b] * rows.excess[b];
    __shared__ Sum::TempStorage scratch;
    double total = Sum(scratch).Sum(v);
    if (!threadIdx.x)
        rows.potential[a] = total;
}

static __global__ void hamiltonian(System s)
{
    int ij = blockIdx.x * blockDim.x + threadIdx.x;
    if (ij >= s.n * s.n)
        return;
    const auto* v = s.rows.potential;
    s.matrix[ij] = s.h0[ij] + .5 * (v[s.owner[ij % s.n]] + v[s.owner[ij / s.n]]) * s.overlap[ij];
}

static __global__ void populations(System s, double beta)
{
    int a = blockIdx.x;
    auto site = s.sites[a];
    double pop = 0;
    for (int j = threadIdx.x; j < s.n; j += threads)
    {
        for (int i = 0; i < site.count; ++i)
        {
            int ij = (site.first + i) * s.n + j;
            pop += s.density[ij] * s.overlap[ij];
        }
    }
    __shared__ Sum::TempStorage scratch;
    double total = Sum(scratch).Sum(pop);
    if (!threadIdx.x)
    {
        double q = s.rows.excess[a];
        s.out[a] = total - site.valence;
        double residual = s.out[a] - q;
        int slot = (s.state->iterations % depth) * s.rows.atoms + a;
        s.diff[slot] = residual;
        s.history[slot] = q + beta * residual;
        if (!isfinite(residual))
            atomicCAS(&s.state->error, 0, 3);
    }
}

// Only the newest row of the Gram matrix changes.
static __global__ void gram(System s)
{
    int j = blockIdx.x;
    auto& st = *s.state;
    if (j > st.iterations)
        return;
    int row = st.iterations % depth;
    int m = s.rows.atoms;
    double value = 0;
    for (int i = threadIdx.x; i < m; i += threads)
        value += s.diff[row * m + i] * s.diff[j * m + i];
    __shared__ Sum::TempStorage scratch;
    double dot = Sum(scratch).Sum(value);
    if (!threadIdx.x)
        st.gram[j][row] = st.gram[row][j] = dot;
}

// One reduction over the atomic residuals makes the device convergence
// decision. Only the tiny bordered solve depends on its scalar result.
static __global__ void decide(System s, ResidualThreshold threshold, int budget, cudaGraphConditionalHandle again)
{
    auto& st = *s.state;
    int m = s.rows.atoms;
    int row = st.iterations % depth;
    double residual = 0;
    for (int i = threadIdx.x; i < m; i += threads)
        residual = fmax(residual, fabs(s.diff[row * m + i]));
    __shared__ Sum::TempStorage scratch;
    double largest = Sum(scratch).Reduce(residual, ::cuda::maximum<>{});
    if (threadIdx.x)
        return;
    st.residual = largest;
    ++st.iterations;
    if (!st.error && (st.factor || st.eigen))
        st.error = 4;
    bool more = SccResidual::finish(threshold(largest), true, st.iterations, budget, st.error);
    cudaGraphSetConditional(again, static_cast<unsigned>(more));
    if (!more)
    {
        st.count = 0;
        return;
    }
    if (st.count == depth)
    {
        st.first = (st.first + 1) % depth;
    }
    else
    {
        ++st.count;
    }
    while (st.count > 1 && !coefficients<depth>(st, depth))
    {
        --st.count;
        st.first = (st.first + 1) % depth;
    }
    if (st.count == 1)
        st.coef[0] = 1;
}

static __global__ void update(System s)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= s.rows.atoms)
        return;
    const auto& st = *s.state;
    double q = 0;
    for (int j = 0; j < st.count; ++j)
        q += st.coef[j] * s.history[((st.first + j) % depth) * s.rows.atoms + a];
    s.rows.excess[a] = st.count ? q : s.out[a];
}

static __global__ void weight(System s)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.n * s.occ)
        s.tmp[i] = s.coeff[i] * s.levels[i / s.n];
}

// Tr(P H0) + 1/2 dq.gamma.dq + repulsion. Sum one atom's columns per block.
static __global__ void contract(System s, const double* repulsion, const sk::Bond* bonds, sk::Bond* forces)
{
    int a = blockIdx.x;
    auto site = s.sites[a];
    double e = 0;
    for (int j = threadIdx.x; j < s.n; j += threads)
    {
        for (int i = 0; i < site.count; ++i)
        {
            int ij = (site.first + i) * s.n + j;
            e += s.density[ij] * s.h0[ij];
        }
    }
    int m = s.rows.atoms;
    double f[3]{};
    for (int j = threadIdx.x; j < m - 1; j += threads)
    {
        int b = s.rows.partner(a, j);
        if (b < 0)
            continue;
        int id = min(a, b) * m + max(a, b);
        if (a < b)
            e += repulsion[id];
        if (bonds)
        {
            for (int k = 0; k < 3; ++k)
                f[k] += (a < b ? 1 : -1) * bonds[id].f[k];
        }
    }
    __shared__ Sum::TempStorage scratch;
    double total = Sum(scratch).Sum(e);
    if (!threadIdx.x)
        s.out[a] = total + .5 * s.rows.excess[a] * s.rows.potential[a];
    if (!bonds)
        return;
    for (int k = 0; k < 3; ++k)
    {
        __syncthreads();
        double sum = Sum(scratch).Sum(f[k]);
        if (!threadIdx.x)
        {
            forces[a].f[k] = sum;
            if (!isfinite(sum))
                atomicCAS(&s.state->error, 0, 3);
        }
    }
}

static __global__ void publish(Frame::Atoms atoms, ForceFault* fault, SystemScalars* scalars, System s,
                               const sk::Bond* forces)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.rows.atoms || s.state->error || !isfinite(s.state->energy))
        return;
    if (!i && scalars)
        scalars->energy += s.state->energy;
    atoms.charge[i] = -s.rows.excess[i];
    if (forces)
    {
        add_force_owned(atoms.fx, i, forces[i].f[0], fault);
        add_force_owned(atoms.fy, i, forces[i].f[1], fault);
        add_force_owned(atoms.fz, i, forces[i].f[2], fault);
    }
}
} // namespace ATV::cuda::semiempirical::internal::dftb2
