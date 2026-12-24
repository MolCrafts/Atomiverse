/// @file cpu/potentials/pair_morse.cpp

#include "atomiverse/cpu/potentials/pair_morse.h"

namespace ATV {
namespace cpu {

PairMorse::PairMorse(double D, double alpha, double r0, double cutoff)
    : Pair(cutoff), law_(D, alpha, r0, cutoff) {}

void PairMorse::compute(const LaunchContext& ctx) {
    loop_.run_radial(ctx, cutoff_, law_, "PairMorse");
}

} // namespace cpu
} // namespace ATV
