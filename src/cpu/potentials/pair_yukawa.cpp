/// @file cpu/potentials/pair_yukawa.cpp
#include "atomiverse/cpu/potentials/pair_yukawa.h"

namespace ATV {
namespace cpu {

PairYukawa::PairYukawa(double A, double kappa, double cutoff)
    : Pair(cutoff), law_(A, kappa, cutoff) {}

void PairYukawa::compute(const LaunchContext& ctx) {
    loop_.run_radial(ctx, cutoff_, law_, "PairYukawa");
}

} // namespace cpu
} // namespace ATV
