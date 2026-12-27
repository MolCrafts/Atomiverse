#pragma once
#include "atomiverse/cpu/replica/replica_expansion.h"
#include "atomiverse/potentials/class2/coefficients.h"

namespace ATV::cuda::internal {
struct EvaluatedBand {
    std::vector<double> x, g, energy;
    std::vector<MetaF64x6> stress;
    int steps, climber;
    bool converged;
    void run(cpu::Frame& initial, const cpu::LinearInterpolation& expansion,
             const std::vector<BondClass2Coeff>& rows, bool harmonic,
             double spring, bool climbing, int warmup, double tolerance,
             double limit, int memory, int budget);
};
} // namespace ATV::cuda::internal
