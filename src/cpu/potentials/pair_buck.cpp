/// @file cpu/potentials/pair_buck.cpp
#include "atomiverse/cpu/potentials/pair_buck.h"

namespace ATV {
namespace cpu {

PairBuck::PairBuck(double A, double rho, double C, double cutoff)
    : Pair(cutoff), law_(A, rho, C, cutoff) {}

void PairBuck::compute(const LaunchContext& ctx) {
    loop_.run_radial(ctx, cutoff_, law_, "PairBuck");
}

} // namespace cpu
} // namespace ATV
