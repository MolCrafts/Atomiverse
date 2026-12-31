/// @file core/dispersion/internal/d3_zero.h
/// @brief Molecular two-body terms of D3 with zero damping.
#pragma once
#include "atomiverse/core/physical_units.h"
#include <cmath>
#include <stdexcept>

namespace ATV::dispersion::internal
{
inline void validate_d3_zero(double s6, double s8, double rs6, double rs8, double cn_cutoff, double pair_cutoff,
                             double s9 = 0)
{
    for (double scale : {s6, s8, s9})
    {
        if (!std::isfinite(scale) || scale < 0)
            throw std::invalid_argument("D3Zero: scales must be finite and nonnegative");
    }
    for (double value : {rs6, rs8, cn_cutoff, pair_cutoff})
    {
        if (!std::isfinite(value) || value <= 0)
        {
            throw std::invalid_argument("D3Zero: radius scales and cutoffs "
                                        "must be finite and positive");
        }
    }
}

inline void validate_d3_bj(double s6, double s8, double a1, double a2, double cn_cutoff, double pair_cutoff,
                           double s9 = 0)
{
    for (double v : {s6, s8, s9, a1, a2, cn_cutoff, pair_cutoff})
    {
        if (!std::isfinite(v) || v < 0)
            throw std::invalid_argument("D3BJ: parameters must be finite and nonnegative");
    }
    if (cn_cutoff <= 0 || pair_cutoff <= 0 || (a1 == 0 && a2 == 0))
        throw std::invalid_argument("D3BJ: positive cutoffs and damping radius required");
}

struct D3Units
{
    double to_bohr, from_hartree, from_atomic_force;

    void prepare(const units::PhysicalUnits& run)
    {
        constexpr auto au = units::PhysicalUnits::from_style(units::Style::electron);
        to_bohr = units::Conversion(run.length(), au.length()).scale();
        from_hartree = units::Conversion(au.energy(), run.energy()).scale();
        from_atomic_force = units::Conversion(au.force(), run.force()).scale();
    }
};

struct D3ZeroPair
{
    double q;                      ///< C8/C6 [Bohr²].
    double radius6_sq, radius8_sq; ///< (rs_n R0)² [Bohr²].

    struct Radial
    {
        double value; ///< -E/C6.
        double slope; ///< (d value/dr)/r, before the coordination derivative.
    };

    [[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        Radial radial(double r2, double s6, double s8) const
    {
        // Both damping factors and the radial slope use the same 1/r².
        const double inv2 = 1 / r2;
        const double x = radius6_sq * inv2;
        const double y = radius8_sq * inv2;
        const double x3 = x * x * x;
        const double y4 = y * y * y * y;
        const double f6 = 1 / (1 + 6 * x3 * x3 * x);
        const double f8 = 1 / (1 + 6 * y4 * y4);
        const double inv6 = inv2 * inv2 * inv2;
        const double t6 = s6 * f6 * inv6;
        const double t8 = s8 * q * f8 * inv6 * inv2;
        return {t6 + t8, (t6 * (14 * (1 - f6) - 6) + t8 * (16 * (1 - f8) - 8)) * inv2};
    }
};
} // namespace ATV::dispersion::internal
