/// @file cpu/potentials/pair_buck.cpp
#include "atomiverse/cpu/potentials/pair_buck.h"
#include "atomiverse/core/pair_kernel.h"

#include <cmath>
#include <stdexcept>

namespace ATV {
namespace cpu {

PairBuck::PairBuck(double A, double rho, double C, double cutoff)
    : Pair(cutoff), A_(A), rho_(rho), C_(C) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairBuck: cutoff must be > 0");
    if (!(rho > 0.0))
        throw std::invalid_argument("PairBuck: rho must be > 0");
    if (!(A >= 0.0))
        throw std::invalid_argument("PairBuck: A must be ≥ 0");
    if (!(C >= 0.0))
        throw std::invalid_argument("PairBuck: C must be ≥ 0");
    cutoff_sq_ = cutoff * cutoff;
    // U(rc) = A exp(-rc/rho) - C/rc^6  (shift so U_shifted(rc)=0)
    const double rc6 = cutoff_sq_ * cutoff_sq_ * cutoff_sq_;
    v_shift_ = A * std::exp(-cutoff / rho) - C / rc6;
}

void PairBuck::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const potentials::internal::BuckKernel law{A_, 1.0 / rho_, C_, v_shift_};
    const auto kernel =
        md::RadialKernel{cutoff_sq_, [&](double r2) {
                             const auto c = law.raw(r2);
                             return md::PairTerm{c.fpair, c.energy};
                         }};
    const md::PairTotals sums = loop_.run(ctx, kernel, "PairBuck");
    f.meta.get(kEnergy) += sums.energy;
    f.meta.get(kEnergyPair) += sums.energy;
    if (ctx.stress_requested)
        sums.virial.flush_to(f.meta.get(kStress));
}

} // namespace cpu
} // namespace ATV
