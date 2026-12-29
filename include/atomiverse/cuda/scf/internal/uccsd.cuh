#pragma once

#include <atomiverse/cuda/device/compat/cuda_runtime.h>
#include <cmath>

namespace ATV::cuda::scf::internal
{
struct Excitation
{
    int i, j, a, b;

    // Invert the strict lower triangle p = i*(i-1)/2 + j.
    __host__ __device__ static int row(int p) { return static_cast<int>((1 + sqrt(1. + 8. * p)) / 2); }
    __host__ __device__ static int pairs(int n) { return n * (n - 1) / 2; }
    __host__ __device__ static Excitation unpack(int k, int n, int na, int nb)
    {
        const int va = n - na;
        const int vb = n - nb;
        for (int spin = 0; spin < 2; ++spin)
        {
            int o = spin ? nb : na;
            int v = spin ? vb : va;
            int oi = spin ? na : 0;
            int vi = spin ? va : 0;
            if (k < o * v)
                return {oi + k / v, -1, vi + k % v, -1};
            k -= o * v;
            if (k < pairs(o) * pairs(v))
            {
                int x = k / pairs(v);
                int y = k % pairs(v);
                int i = row(x);
                int a = row(y);
                return {oi + i, oi + x - pairs(i), vi + a, vi + y - pairs(a)};
            }
            k -= pairs(o) * pairs(v);
        }
        return {k / (nb * va * vb), na + k / (va * vb) % nb, k / vb % va, va + k % vb};
    }
};

} // namespace ATV::cuda::scf::internal
