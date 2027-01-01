#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_VORONOI_HD __host__ __device__
#else
#define ATV_VORONOI_HD
#endif

namespace ATV::observe::internal
{

/// Bins locate candidates. Bisectors use the original relative coordinate:
/// subtracting two separately wrapped positions can change which side of
/// the coincidence threshold a pair lies on.
class VoronoiSite
{
  public:
    ATV_VORONOI_HD void index(int d, double x, double length, int bins)
    {
        position_[d] = x;
        const double r = std::fmod(x, length);
        periods_[d] = std::nearbyint((x - r) / length) - (r < 0 ? 1.0 : 0.0);
        const double wrapped = r < 0 ? r + length : r;
        const int i = static_cast<int>(wrapped / length * bins);
        bin_[d] = i < bins ? i : bins - 1;
    }

    [[nodiscard]] ATV_VORONOI_HD int bin(int d) const { return bin_[d]; }

    [[nodiscard]] ATV_VORONOI_HD double displacement(const VoronoiSite& other, int d, int image, double length) const
    {
        const double shift = (periods_[d] - other.periods_[d]) + image;
        return std::fma(shift, length, other.position_[d] - position_[d]);
    }

  private:
    double position_[3], periods_[3];
    int bin_[3];
};

} // namespace ATV::observe::internal

#undef ATV_VORONOI_HD
