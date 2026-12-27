#pragma once

namespace ATV::internal {
#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_SUM_HD __host__ __device__
#else
#define ATV_SUM_HD
#endif

/// TwoSum retains the addition error even when partials cancel. Both
/// OpenMP and CUB can combine these partials in any parallel tree.
struct CompensatedSum {
    double hi = 0, lo = 0;

    ATV_SUM_HD CompensatedSum& operator+=(CompensatedSum b) {
        const double sum = hi + b.hi;
        const double z = sum - hi;
        lo += b.lo + ((hi - (sum - z)) + (b.hi - z));
        hi = sum;
        return *this;
    }
    ATV_SUM_HD CompensatedSum& operator+=(double x) {
        return *this += CompensatedSum{x};
    }
    ATV_SUM_HD explicit operator double() const { return hi + lo; }
};
#undef ATV_SUM_HD
} // namespace ATV::internal
