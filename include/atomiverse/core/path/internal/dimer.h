#pragma once
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>

#include "atomiverse/core/random.h"

namespace ATV::path::internal
{
inline void validate_tolerances(double f_tol, double rot_tol)
{
    if (!(f_tol > 0) || !std::isfinite(f_tol) || !(rot_tol > 0) || !std::isfinite(rot_tol))
        throw std::invalid_argument("Dimer: f_tol and rot_tol must be positive and finite");
}
inline void validate_steps(double delta, double dR, int max_rotations)
{
    if (!(delta > 0) || !std::isfinite(delta) || !(dR > 0) || !std::isfinite(dR))
        throw std::invalid_argument("Dimer: delta and dR must be positive and finite");
    if (max_rotations < 1)
        throw std::invalid_argument("Dimer: max_rotations must be ≥ 1");
}
inline void validate_springs(double kx, double ky)
{
    if (!(kx > 0 && ky > 0 && std::isfinite(kx) && std::isfinite(ky)))
        throw std::invalid_argument("Dimer: kx, ky must be positive and finite");
}

inline void normalize_mode(std::span<double> mode)
{
    const double norm = std::sqrt(std::inner_product(mode.begin(), mode.end(), mode.begin(), 0.0));
    if (!(norm > 0) || !std::isfinite(norm))
        throw std::domain_error("Dimer: invalid mode norm");
    for (auto& x : mode)
        x /= norm;
}

// The host generates the same Cartesian sequence before either backend runs.
inline void initial_mode(std::span<double> mode, std::uint64_t seed, bool planar)
{
    if (planar)
    {
        for (std::size_t i = 1; i < mode.size(); i += 3)
            mode[i] = 1;
    }
    else
    {
        std::mt19937_64 rng(seed);
        random::Normal gaussian;
        for (auto& v : mode)
            v = gaussian(rng);
    }
    normalize_mode(mode);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define ATV_DIMER_HD __host__ __device__
#else
#define ATV_DIMER_HD
#endif
struct DimerAngles
{
    double curvature, residual, derivative;
    // Kästner & Sherwood, JCP 128, 014106 (2008), eqs. 5–8.
    // atan2 gives π/4 for zero curvature and a nonzero residual.
    [[nodiscard]] ATV_DIMER_HD double trial_angle() const
    {
        const double angle = 0.5 * std::atan2(-derivative, 2 * std::abs(curvature));
        return 1 - std::cos(2 * angle) > 1e-14 ? angle : 0;
    }

    [[nodiscard]] ATV_DIMER_HD double minimum_angle(double trial, double trial_curvature) const
    {
        const double b = 0.5 * derivative;
        const double a = (curvature - trial_curvature + b * std::sin(2 * trial)) / (1 - std::cos(2 * trial));
        // Select the minimum of const + a cos(2φ) + b sin(2φ).
        return 0.5 * std::atan2(-b, -a);
    }

    [[nodiscard]] ATV_DIMER_HD bool at_saddle(double force, double f_tol, double rot_tol) const
    {
        return force < f_tol && residual < rot_tol && curvature < 0;
    }
};
ATV_DIMER_HD inline double translation(double limit, double force)
{
    return force < 1 && .5 * force < limit ? .5 * force : limit;
}
#undef ATV_DIMER_HD
} // namespace ATV::path::internal
