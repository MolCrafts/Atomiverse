#pragma once
#ifndef ATV_GPU_HIP
#include "atomiverse/cuda/device/error.cuh"
#include "scf_control.cuh"
#include <atomiverse/cuda/device/compat/cooperative_groups.h>
#include <thrust/complex.h>

namespace ATV::cuda::gpw::internal
{
// NOLINTNEXTLINE(misc-anonymous-namespace-in-header): each file that includes these kernels needs its own
namespace
{

// XsyevBatched can switch to a host norm check even with zero reported
// host workspace. Keep only small projected problems on the batched path.
constexpr int batched_rank_limit = 256;

__device__ double adjoint(double v) { return v; }
__device__ thrust::complex<double> adjoint(thrust::complex<double> v) { return thrust::conj(v); }
__device__ double diagonal(double v) { return v; }
__device__ double diagonal(thrust::complex<double> v) { return v.real(); }

template <class T>
struct Pivot
{
    int i, j;
    double c;
    T s;
};

// Extend the SCF cyclic Jacobi schedule to a cooperative grid and complex
// Hermitian tiles. Each pair of pivots owns one 2x2 tile and its adjoint.
template <class T>
// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel; its rounds share the grid barriers
__global__ void hermitian_jacobi(int n, T* a, T* vectors, double* levels, int* info, const ScfControl* control)
{
    if (control && !control->updating())
        return;
    auto grid = cooperative_groups::this_grid();
    const int tid = static_cast<int>(grid.thread_rank());
    const int stride = static_cast<int>(grid.size());
    const int pairs = (n + 1) / 2;
    const int ring = 2 * pairs - 1;
    auto* pivots = reinterpret_cast<Pivot<T>*>(vectors + n * n);
    auto* changed = reinterpret_cast<int*>(pivots + pairs);
    if (!tid)
        *info = 0;
    for (int k = tid; k < n * n; k += stride)
    {
        int i = k % n;
        int j = k / n;
        if (i < j)
            a[k] = adjoint(a[j + n * i]);
        vectors[k] = T(i == j ? 1. : 0.);
    }
    grid.sync();
    for (int sweep = 0; sweep < 48; ++sweep)
    {
        if (!tid)
            *changed = 0;
        grid.sync();
        for (int round = 0; round < ring; ++round)
        {
            for (int p = tid; p < pairs; p += stride)
            {
                int i = (round + p) % ring;
                int j = p ? (round + ring - p) % ring : ring;
                Pivot<T> pivot{i, j, 1., T(0.)};
                if (j < n)
                {
                    const double x = diagonal(a[i + n * i]);
                    const double y = diagonal(a[j + n * j]);
                    const T b = a[j + n * i];
                    const double mag = sqrt(diagonal(b * adjoint(b)));
                    if (!isfinite(x) || !isfinite(y) || !isfinite(mag))
                    {
                        atomicExch(info, -1);
                    }
                    else if (mag > 2.22e-16 * fmax(1., fmax(fabs(x), fabs(y))))
                    {
                        const double gap = 0.5 * (y - x);
                        const double t = mag / (gap + copysign(hypot(gap, mag), gap));
                        pivot.c = rsqrt(1. + t * t);
                        pivot.s = b * (pivot.c * t / mag);
                        a[i + n * i] = T(x - t * mag);
                        a[j + n * j] = T(y + t * mag);
                        a[j + n * i] = a[i + n * j] = T(0.);
                        atomicExch(changed, 1);
                    }
                }
                pivots[p] = pivot;
            }
            grid.sync();
            for (int task = tid; task < pairs * pairs; task += stride)
            {
                int r = task % pairs;
                int q = task / pairs;
                if (r >= q)
                    continue;
                auto [i, j, c, s] = pivots[r];
                auto [k, l, d, u] = pivots[q];
                // Only pair zero can include the dummy column (odd rank).
                const T x = a[i + k * n];
                const T y = a[i + l * n];
                const T z = j < n ? a[j + k * n] : T(0.);
                const T w = j < n ? a[j + l * n] : T(0.);
                const T f = c * x - adjoint(s) * z;
                const T g = c * y - adjoint(s) * w;
                const T h = s * x + c * z;
                const T v = s * y + c * w;
                a[i + k * n] = d * f - u * g;
                a[k + i * n] = adjoint(a[i + k * n]);
                a[i + l * n] = adjoint(u) * f + d * g;
                a[l + i * n] = adjoint(a[i + l * n]);
                if (j < n)
                {
                    a[j + k * n] = d * h - u * v;
                    a[k + j * n] = adjoint(a[j + k * n]);
                    a[j + l * n] = adjoint(u) * h + d * v;
                    a[l + j * n] = adjoint(a[j + l * n]);
                }
            }
            for (int task = tid; task < n * pairs; task += stride)
            {
                const auto [i, j, c, s] = pivots[task / n];
                if (j >= n)
                    continue;
                int row = task % n;
                T x = vectors[row + i * n];
                T y = vectors[row + j * n];
                vectors[row + i * n] = c * x - s * y;
                vectors[row + j * n] = adjoint(s) * x + c * y;
            }
            grid.sync();
        }
        const int again = *changed;
        grid.sync();
        if (!again)
            break;
        if (sweep == 47 && !tid && !*info)
            *info = 1;
    }
    // Stable eigenvalue ranks. Keep the permutation separate until every
    // thread has finished reading the diagonal.
    auto* order = reinterpret_cast<int*>(pivots);
    for (int i = tid; i < n; i += stride)
    {
        double x = diagonal(a[i + n * i]);
        int rank = 0;
        for (int j = 0; j < n; ++j)
        {
            double y = diagonal(a[j + n * j]);
            rank += y < x || (x == y && j < i);
        }
        order[i] = rank;
        levels[rank] = x;
    }
    grid.sync();
    for (int k = tid; k < n * n; k += stride)
        a[k % n + order[k / n] * n] = vectors[k];
}

template <class T>
void solve_jacobi(int n, void* a, void* work, double* levels, int* info, ScfControl* control, int blocks,
                  cudaStream_t stream)
{
    void* args[] = {&n, &a, &work, &levels, &info, &control};
    ATV_CUDA_CHECK(cudaLaunchCooperativeKernel(hermitian_jacobi<T>, blocks, 128, args, 0, stream));
}
} // namespace
} // namespace ATV::cuda::gpw::internal
#endif
