#pragma once
#include "atomiverse/core/unit_constants.h"
#include <cmath>
#include <stdexcept>

namespace ATV::electronic::internal
{
// Chemical potential and bracket in units of kT relative to the HOMO.
// Adding a sub-microhartree shift to an absolute energy loses count precision.
struct Gfn1Fermi
{
    // Open shells use the fitted thermal constant [Eh/K]. Singlets retain
    // the CODATA width used by the paired model.
    static constexpr double reference_kb_eh = 3.166808578545117e-6;

    static double width(double kelvin, int unpaired = 0)
    {
        if (!std::isfinite(kelvin) || kelvin < 0)
        {
            throw std::invalid_argument("GFN1: electronic temperature must be "
                                        "finite and nonnegative [K]");
        }
        if (kelvin <= 0.1)
            return 0.;
        return unpaired ? kelvin * reference_kb_eh : kelvin * units::kB_ev_per_k * units::kEvInHartree;
    }

    double ref, lo, hi, mu;

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    Gfn1Fermi(const double* eps, int n, int pairs, double kt)
        : ref(eps[pairs - 1]), lo((eps[0] - ref) / kt - 50), hi((eps[n - 1] - ref) / kt + 50),
          mu(0.5 * (eps[pairs] - ref) / kt)
    {
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
        void advance(double residual, double slope)
    {
        (residual < 0 ? lo : hi) = mu;
        const double trial = slope > 0 ? mu - residual / slope : mu;
        mu = trial > lo && trial < hi ? trial : 0.5 * (lo + hi);
    }
};
} // namespace ATV::electronic::internal
