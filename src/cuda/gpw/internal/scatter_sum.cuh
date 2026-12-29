#pragma once

#include "atomiverse/cuda/frame/force_codec.h"

namespace ATV::cuda::gpw::internal
{

// A second word keeps periodic density and resident force scatters independent
// of block scheduling. Split at 2^-12 (exact coarse sums up to 2^41 in atomic
// units). Each signed fractional wrap transfers one coarse tick, so even long
// lists retain resolution 2^-76. No reader observes a partially updated pair.
struct ScatterSum
{
    double* whole;
    unsigned long long* fraction;

    __device__ void add(long i, double x) const
    {
        if (!fraction || !(fabs(x) < 0x1p41))
        {
            atomicAdd(whole + i, x);
            return;
        }
        // Screened tails fit directly in the signed fractional word.
        // Keep the positive half-tick boundary on the split path.
        double coarse = 0;
        long long low = 0;
        if (fabs(x) < 0x1p-13)
        {
            low = __double2ll_rn(x * 0x1p76);
        }
        else
        {
            coarse = nearbyint(x * 0x1p12) * 0x1p-12;
            const double ticks = (x - coarse) * 0x1p76;
            if (ticks == 0x1p63)
                coarse += 0x1p-12;
            low = ticks == 0x1p63 ? LLONG_MIN : llrint(ticks);
        }
        if (low)
        {
            const auto old = atomicAdd(fraction + i, static_cast<unsigned long long>(low));
            long long sum = 0;
            if (!force_codec::sum_word(static_cast<long long>(old), low, sum))
                coarse += low > 0 ? 0x1p-12 : -0x1p-12;
        }
        if (coarse != 0)
            atomicAdd(whole + i, coarse);
    }
};

static __global__ void finish_scatter(ScatterSum sum, long n)
{
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n)
        sum.whole[i] += static_cast<long long>(sum.fraction[i]) * 0x1p-76;
}

} // namespace ATV::cuda::gpw::internal
