#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>

namespace ATV::path::internal {
inline void validate_search(double delta, double dR, double rot_tol,
                            double f_tol, int max_rotations) {
    for (double value : {delta, dR, rot_tol, f_tol})
        if (!(value > 0) || !std::isfinite(value))
            throw std::invalid_argument(
                "Dimer: steps and tolerances must be positive and finite");
    if (max_rotations < 1)
        throw std::invalid_argument("Dimer: max_rotations must be ≥ 1");
}
enum class ModeLayout { Interleaved, Planes };

// Draw and accumulate in Cartesian order regardless of the storage layout.
template <ModeLayout layout = ModeLayout::Interleaved>
inline void initial_mode(std::span<double> mode, int n, std::uint64_t seed,
                         bool planar) {
    constexpr bool planes = layout == ModeLayout::Planes;
    constexpr std::size_t atom_stride = planes ? 1 : 3;
    const std::size_t axis_stride = planes ? n : 1;
    if (planar) {
        const double y = 1 / std::sqrt(n);
        for (int i = 0; i < n; ++i)
            mode[i * atom_stride + axis_stride] = y;
        return;
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gaussian;
    double squared = 0;
    for (int i = 0; i < n; ++i)
        for (int axis = 0; axis < 3; ++axis) {
            const double value = gaussian(rng);
            mode[i * atom_stride + axis * axis_stride] = value;
            squared += value * value;
        }
    const double norm = std::sqrt(squared);
    for (auto& x : mode)
        x /= norm;
}

#ifdef __CUDACC__
#define ATV_DIMER_HD __host__ __device__
#else
#define ATV_DIMER_HD
#endif
struct DimerAngles {
    double curvature, residual, derivative;
    // Kästner & Sherwood, JCP 128, 014106 (2008), eqs. 5–8.
    // atan2 gives π/4 for zero curvature and a nonzero residual.
    ATV_DIMER_HD double trial_angle() const {
        const double angle =
            0.5 * std::atan2(-derivative, 2 * std::abs(curvature));
        return 1 - std::cos(2 * angle) > 1e-14 ? angle : 0;
    }

    ATV_DIMER_HD double minimum_angle(double trial,
                                      double trial_curvature) const {
        const double b = 0.5 * derivative;
        const double a = (curvature - trial_curvature + b * std::sin(2 * trial))
                         / (1 - std::cos(2 * trial));
        // Select the minimum of const + a cos(2φ) + b sin(2φ).
        return 0.5 * std::atan2(-b, -a);
    }

    ATV_DIMER_HD bool at_saddle(double force, double f_tol,
                                double rot_tol) const {
        return force < f_tol && residual < rot_tol && curvature < 0;
    }
};
ATV_DIMER_HD inline double translation(double limit, double force) {
    return force < 1 && .5 * force < limit ? .5 * force : limit;
}
#undef ATV_DIMER_HD
} // namespace ATV::path::internal
