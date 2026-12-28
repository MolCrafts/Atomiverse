/// @file cpu/potentials/pair_morse.cpp

#include "atomiverse/cpu/potentials/pair_morse.h"

namespace ATV::cpu
{

PairMorse::PairMorse(double D, double alpha, double r0, double cutoff) : Pair(cutoff), law_(D, alpha, r0, cutoff) {}

void PairMorse::compute(const LaunchContext& ctx) { loop_.run_radial(ctx, pair_cutoff(), law_, "PairMorse"); }

} // namespace ATV::cpu
