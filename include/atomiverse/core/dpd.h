/// @file core/dpd.h
/// @brief Groot–Warren DPD arithmetic for a single minimum-image pair.
#pragma once

#include <cmath>
#include <cstdint>

#include "atomiverse/core/precision.h"
#include "atomiverse/core/unit_constants.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_DPD_HD __host__ __device__
#else
#define ATV_DPD_HD
#endif

namespace ATV::potentials::internal {

/// Signed tag order is independent of the row order and the pair owner.
/// Arithmetic wraps modulo 2^64, including the setup draw at step −1.
ATV_DPD_HD inline double dpd_gaussian(std::uint64_t seed, std::uint64_t step,
                                      TagInt i, TagInt j) {
    std::uint64_t s = seed ^ (step * 0x9e3779b97f4a7c15ULL);
    s ^= static_cast<std::uint64_t>(i < j ? i : j) * 0xbf58476d1ce4e5b9ULL;
    s ^= static_cast<std::uint64_t>(i < j ? j : i) * 0x94d049bb133111ebULL;
    s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ULL;
    s = (s ^ (s >> 27)) * 0x94d049bb133111ebULL;
    s ^= s >> 31;
    // Both uniforms are strictly inside (0,1), even for an all-zero word.
    const double u1 =
        static_cast<double>((s & 0xffffffffULL) + 1) / 4294967297.0;
    const double u2 = static_cast<double>((s >> 32) + 1) / 4294967297.0;
    return ::sqrt(-2.0 * ::log(u1)) * ::cos(2.0 * units::pi * u2);
}

/// LAMMPS stable_22Jul2025 DPD-BASIC/pair_dpd.cpp, PairDPD::compute,
/// ordinary pairs. ATV uses a tag-keyed draw with the opposite noise sign
/// and retains the conservative factor separately for the energy virial.
struct DpdPair {
    double energy = 0;
    double conservative = 0;
    double weight = 0;
    double inv_r = 0;

    ATV_DPD_HD DpdPair(double r2, double cutoff, double a) {
        const double r = ::sqrt(r2);
        if (r < 1e-10 || r >= cutoff)
            return;
        inv_r = 1.0 / r;
        weight = 1.0 - r / cutoff;
        conservative = a * weight * inv_r;
        energy = 0.5 * a * cutoff * (weight * weight);
    }

    /// Force multiplier for ri − rj. dot is (ri − rj)·(vi − vj).
    ATV_DPD_HD double force(double dot, double gamma, double sigma,
                            double inv_sqrt_dt, double theta) const {
        const double drag = gamma * (weight * weight) * (dot * inv_r);
        const double noise = sigma * weight * theta * inv_sqrt_dt;
        return conservative - (drag + noise) * inv_r;
    }
};

} // namespace ATV::potentials::internal

#undef ATV_DPD_HD
