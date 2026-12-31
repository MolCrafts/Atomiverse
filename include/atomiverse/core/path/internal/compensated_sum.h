#pragma once

namespace ATV::path::internal
{

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_ARC_HD __host__ __device__
#else
#define ATV_ARC_HD
#endif

// Preserve small contributions through cancellation in the tangent dot
// product and through differences of adjacent arc coordinates.
struct CompensatedSum
{
    double high, low;
    ATV_ARC_HD void operator+=(double value) { *this = *this + CompensatedSum{value, 0}; }
    ATV_ARC_HD CompensatedSum operator+(CompensatedSum other) const
    {
        double s = high + other.high;
        double b = s - high;
        double error = ((high - (s - b)) + (other.high - b)) + (low + other.low);
        double h = s + error;
        return {h, error - (h - s)};
    }
};

#undef ATV_ARC_HD
} // namespace ATV::path::internal
