/// @file core/planewave/internal/d2.h
/// @brief Host/device pair kernel of periodic Grimme D2 (plane-wave
///        dispersion).
///
/// The oracle is QE 7.6 `Modules/mm_dispersion.f90` (`energy_london`,
/// `force_london`, `stres_london`); method of S. Grimme, J. Comput. Chem. 27,
/// 1787 (2006). Parameters come from `core/dispersion/dftd2_parameters.h`,
/// condensed per species pair into `D2Pair`. Lengths are Bohr, energies
/// Hartree; the derivative is taken with respect to the *squared* distance,
/// as in `d3.h`.
#pragma once

#include <cmath>

#ifdef __CUDACC__
#define ATV_D2_HD __host__ __device__
#else
#define ATV_D2_HD
#endif

namespace ATV::pw::internal::d2 {

/// @brief Damping steepness β (QE `beta = 20`; Grimme 2006 d = 20).
inline constexpr double kSteepness = 20;
/// @brief Damping argument β (r/R − 1) from which QE's `energy_london` takes
///        f = 1 (e⁻⁴⁰ ≈ 4·10⁻¹⁸ relative); the forces and the virial use the
///        same switch here, a difference below that bound.
inline constexpr double kSaturation = 40;

/// @brief One species pair: the scaled coefficient and the radius sum.
struct D2Pair {
    double c6;     ///< s6 √(C6_i C6_j) [Ha Bohr⁶].
    double radius; ///< R0_i + R0_j [Bohr], > 0.
};

/// @brief Energy of one pair image and its derivative in r².
struct PairTerm {
    double energy;     ///< −c6 f/r⁶ [Ha].
    double derivative; ///< ∂energy/∂r² [Ha/Bohr²].
};

/// @brief D2 energy of one pair image (`energy_london`) and ∂/∂r².
///
/// With x = β (r/R − 1), f = 1/(1 + e⁻ˣ) and A = c6 f/r⁶:
/// E = −A and ∂E/∂r² = A (6 − β r/R · e⁻ˣ f)/(2 r²).
/// @param pair Coefficient and radius sum of the species pair.
/// @param squared Squared distance r² [Bohr²], > 0.
/// @return Energy [Ha] and its r² derivative [Ha/Bohr²].
ATV_D2_HD inline PairTerm pair(const D2Pair& pair, double squared) {
    const double scaled = kSteepness * std::sqrt(squared) / pair.radius;
    const double argument = scaled - kSteepness; // x
    const double tail = argument < kSaturation ? std::exp(-argument) : 0;
    const double damping = 1 / (1 + tail);
    const double inverse = 1 / squared;
    const double attraction =
        pair.c6 * damping * inverse * inverse * inverse; // A
    return {-attraction,
            0.5 * attraction * inverse * (6 - scaled * tail * damping)};
}

} // namespace ATV::pw::internal::d2
#undef ATV_D2_HD
