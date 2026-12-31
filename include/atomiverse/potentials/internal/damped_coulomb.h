#pragma once

#include "atomiverse/core/pair_kernel.h"
#include "atomiverse/core/unit_system.h"
#include <numbers>
#include <optional>

namespace ATV::potentials::internal
{

// DSF and Wolf Coulomb. Both shifts use exact erfc at the cutoff, even for
// polynomial DSF.
template <bool DSF>
struct DampedCoulomb
{
    double alpha, cutoff_sq, b, force_shift, energy_shift, self;
    std::optional<double> fixed_constant; ///< Coulomb constant; unset, the one of the run units.

    DampedCoulomb(double a, double rc) : alpha(a), cutoff_sq(rc * rc)
    {
        if (!std::isfinite(a) || a < 0 || !std::isfinite(rc) || rc <= 0)
            throw std::invalid_argument("Damped Coulomb requires finite alpha >= 0 and cutoff > 0");
        b = 2 * a * std::numbers::inv_sqrtpi;
        const double x = a * rc;
        const double h = std::erfc(x) / rc;
        force_shift = -(h + b * std::exp(-x * x)) / rc;
        energy_shift = DSF ? h - rc * force_shift : h;
        self = -0.5 * (energy_shift + b);
    }

    static void validate_weights(double s12, double s13, double s14)
    {
        for (double s : {s12, s13, s14})
        {
            if (!(s >= 0 && s <= 1))
                throw std::invalid_argument("Coulomb shell weights must be in [0,1]");
        }
    }

    void set_constant(double k)
    {
        if (!(k > 0) || !std::isfinite(k))
            throw std::invalid_argument("Coulomb constant must be finite and positive");
        fixed_constant = k;
    }

    [[nodiscard]] double constant(const units::UnitSystem& units) const
    {
        return fixed_constant ? *fixed_constant : units.coulomb_constant();
    }

    // erfc of Abramowitz & Stegun 7.1.26 in the work precision.
    template <class T>
    ATV_PAIR_HD static T dsf_erfc(T x, T gaussian)
    {
        const T t = T(1) / (T(1) + T(0.3275911) * x);
        T polynomial = T(-1.453152027) + t * T(1.061405429);
        polynomial = T(1.421413741) + t * polynomial;
        polynomial = T(-0.284496736) + t * polynomial;
        polynomial = T(0.254829592) + t * polynomial;
        return t * polynomial * gaussian;
    }

    // Per unit K qi qj for a survivor. Subtract the excluded bare share
    // separately, even for a completely excluded pair.
    template <class T>
    [[nodiscard]] ATV_PAIR_HD PairContribution<T> factors(T r2, T r, T inv, T screened, T gaussian) const
    {
        const T shift = r2 * T(force_shift);
        T energy = screened - r * T(energy_shift);
        if constexpr (DSF)
            energy -= shift;
        return {(screened + T(b) * r * gaussian + shift) * (inv * inv * inv), energy * inv};
    }
};
} // namespace ATV::potentials::internal
