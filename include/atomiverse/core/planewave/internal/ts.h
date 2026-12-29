/// @brief Free-atom parameters and volume response of periodic TS dispersion.
/// Tkatchenko–Scheffler: Hirshfeld volume ratios scale C6, the polarizability
/// and the van der Waals radius.
#pragma once

#include "atomiverse/core/planewave/internal/d2.h"
#include <stdexcept>

namespace ATV::pw::internal::ts
{

struct Element
{
    double alpha, c6, radius; // atomic units
};

inline Element element(int z)
{
    static constexpr Element data[] = {{4.5, 6.5, 3.1},   {1.38, 1.46, 2.65}, {164.2, 1387, 4.16}, {38, 214, 4.17},
                                       {21, 99.5, 3.89},  {12, 46.6, 3.59},   {7.4, 24.2, 3.34},   {5.4, 15.6, 3.19},
                                       {3.8, 9.52, 3.04}, {2.67, 6.38, 2.91}, {162.7, 1556, 3.73}, {71, 627, 4.27},
                                       {60, 528, 4.33},   {37, 305, 4.20},    {25, 185, 4.01},     {19.6, 134, 3.86},
                                       {15, 94.6, 3.71},  {11.1, 64.3, 3.55}};
    if (z < 1 || z > 18)
        throw std::invalid_argument("PW TS supports Z = 1..18");
    return data[z - 1];
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double mixed_c6(Element a, Element b)
{
    return 2 * a.c6 * b.c6 / (b.alpha / a.alpha * a.c6 + a.alpha / b.alpha * b.c6);
}

// Since f depends only on r/R, R dE/dR = -(r dE/dr + 6E).
// Each radius scales as V^(1/3), each end of C6 linearly in V.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
    inline double volume_derivative(d2::PairTerm term, double squared, double radius_fraction, double volume)
{
    return (term.energy - (2 * squared * term.derivative + 6 * term.energy) * radius_fraction / 3) / volume;
}
} // namespace ATV::pw::internal::ts
