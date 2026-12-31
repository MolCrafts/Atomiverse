/// @file cpu/multiscale/internal/eam_switch.h
/// @brief Quintic switch shared by site energies and their path derivatives.
#pragma once

#include <algorithm>

namespace ATV::cpu::multiscale::internal
{

// Bound amplification of radius rounding to 12 bits in the normalized gap.
// A narrower window can give identical rounded radii at distinct switch values.
inline constexpr double minimum_switch_fraction = 0x1p-12;

struct EAMSwitch
{
    double value, slope;
};

inline EAMSwitch switching(double gap, double width)
{
    if (width == 0 || gap >= width)
        return {1, 0};
    // A squared distance inside the cutoff can still round to the cutoff after sqrt.
    const double t = std::max(0., gap / width);
    const double u = t * (1 - t);
    return {t * t * t * (10 - t * (15 - 6 * t)), -30 * u * u / width};
}

} // namespace ATV::cpu::multiscale::internal
