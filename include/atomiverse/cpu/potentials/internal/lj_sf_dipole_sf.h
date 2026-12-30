/// @file cpu/potentials/internal/lj_sf_dipole_sf.h
/// @brief Force-shifted 12-6 and permanent point multipoles through dipole order.
#pragma once

#include "atomiverse/core/pair_kernel.h"
#include <cmath>
#include <stdexcept>

namespace ATV::cpu::internal
{

/// @brief LJ cutoff force and angular derivatives for the point-dipole pair loop.
/// The electrostatic tangent is taken at fixed direction (Allen & Tildesley,
/// Computer Simulation of Liquids, Eq. 5.13 and App. C.3). For angular
/// amplitude f and t = r/C, f/r^n acquires 1 - (n+1)t^n + n t^(n+1).
/// The 12-6 tangent instead uses r², giving a constant shift of -U'(r)/r.
class LJSFDipoleSFKernel
{
  public:
    /// @brief Validate the resolved radii and compute the LJ tangent coefficient.
    /// @param epsilon Well depth [energy].
    /// @param sigma Zero of the unshifted 12-6 potential [length].
    /// @param lj_cut 12-6 cutoff [length].
    /// @param coul_cut Multipole cutoff [length].
    /// @return Radial force divided by distance at the LJ cutoff [energy/length²].
    [[nodiscard]] static double edge_force(double epsilon, double sigma, double lj_cut, double coul_cut)
    {
        const potentials::LJKernel lj{epsilon, sigma * sigma, lj_cut * lj_cut, 0};
        const double coul_sq = coul_cut * coul_cut;
        if (!std::isfinite(epsilon) || epsilon < 0 || !std::isfinite(lj.sigma_sq) || sigma <= 0 || lj.sigma_sq == 0 ||
            !std::isfinite(lj.cutoff_sq) || lj_cut <= 0 || lj.cutoff_sq == 0 || !std::isfinite(coul_sq) ||
            coul_cut <= 0 || coul_sq == 0)
        {
            throw std::invalid_argument(
                "LJSFDipoleSF needs finite epsilon >= 0, sigma > 0 and positive finite cutoffs");
        }
        return lj.raw(lj.cutoff_sq, 0.0, 0.0).fpair;
    }

    // The coefficients along each moment also multiply its cross product with the displacement.
    template <class T>
    struct Angular
    {
        T qq, qmu, mumu, radial, along_u, along_v, couple;
    };

    template <class T>
    [[nodiscard]] static Angular<T> multipoles(T t, T inv2, T k1, T qi, T qj, T a, T b, T dot)
    {
        const T gap = 1 - t;
        const T gap2 = gap * gap;
        const T h = gap * (1 + t);
        const T p = gap2 * (1 + 2 * t);
        const T b_shift = gap2 * (1 + 2 * t + 3 * t * t);
        const T a_shift = h * (1 + t * t);
        const T projection = a * b * inv2;
        const T tensor = dot - 3 * projection;
        const T mixed = qi * b - qj * a;
        const T k3 = k1 * inv2;
        const T k5 = 3 * k3 * inv2;
        // Only the radial dipole derivative takes A. Differentiating the
        // direction leaves the energy shift B on the transverse force.
        return {k1 * qi * qj * gap2,
                k3 * p * mixed,
                k3 * b_shift * tensor,
                k3 * h * qi * qj + k5 * (h * mixed + a_shift * tensor - 2 * b_shift * projection),
                k3 * p * qj + k5 * b_shift * b,
                -k3 * p * qi + k5 * b_shift * a,
                k3 * b_shift};
    }
};

} // namespace ATV::cpu::internal
