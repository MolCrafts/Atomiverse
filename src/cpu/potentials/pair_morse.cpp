/// @file cpu/potentials/pair_morse.cpp

#include "atomiverse/cpu/potentials/pair_morse.h"
#include "atomiverse/core/pair_kernel.h"

#include <cmath>
#include <stdexcept>

namespace ATV {
namespace cpu {

PairMorse::PairMorse(double D, double alpha, double r0, double cutoff)
    : Pair(cutoff), D_(D), alpha_(alpha), r0_(r0) {
    if (!(cutoff > 0.0))
        throw std::invalid_argument("PairMorse: cutoff must be > 0");
    cutoff_sq_ = cutoff * cutoff;
    // Shift the potential so V(cutoff) = 0 — no jump at the cutoff,
    // matching LAMMPS `pair_modify shift yes`.
    const double xc = std::exp(-alpha * (cutoff - r0));
    v_shift_ = D * (1.0 - xc) * (1.0 - xc);
}

void PairMorse::compute(const LaunchContext& ctx) {
    auto& f = ctx.frame;
    const potentials::internal::MorseKernel law{D_, alpha_, r0_, v_shift_};
    const auto kernel =
        md::RadialKernel{cutoff_sq_, [&](double r2) {
                             const auto c = law.raw(r2);
                             return md::PairTerm{c.fpair, c.energy};
                         }};
    const md::PairTotals sums = loop_.run(ctx, kernel, "PairMorse");
    f.meta.get(kEnergy) += sums.energy;
    f.meta.get(kEnergyPair) += sums.energy;
    if (ctx.stress_requested)
        sums.virial.flush_to(f.meta.get(kStress));
}

} // namespace cpu
} // namespace ATV
