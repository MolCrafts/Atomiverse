/// @file cpu/potentials/pair_yukawa.cpp
#include "atomiverse/cpu/potentials/pair_yukawa.h"
#include "atomiverse/core/pair_kernel.h"

#include <cmath>
#include <stdexcept>

namespace ATV {
namespace cpu {

PairYukawa::PairYukawa(double A, double kappa, double cutoff)
    : Pair(cutoff), A_(A), kappa_(kappa) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairYukawa: cutoff must be > 0");
    if (!(kappa >= 0.0))
        throw std::invalid_argument("PairYukawa: kappa must be ≥ 0");
    cutoff_sq_ = cutoff * cutoff;
    const double urc = A * std::exp(-kappa * cutoff) / cutoff;
    v_shift_ = urc;
}

void PairYukawa::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const potentials::internal::YukawaKernel law{A_, kappa_, v_shift_};
    const auto kernel =
        md::RadialKernel{cutoff_sq_, [&](double r2) {
                             const auto c = law.raw(r2);
                             return md::PairTerm{c.fpair, c.energy};
                         }};
    const md::PairTotals sums = loop_.run(ctx, kernel, "PairYukawa");
    f.meta.get(kEnergy) += sums.energy;
    f.meta.get(kEnergyPair) += sums.energy;
    if (ctx.stress_requested)
        sums.virial.flush_to(f.meta.get(kStress));
}

} // namespace cpu
} // namespace ATV
