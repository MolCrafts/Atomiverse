#pragma once

#include "atomiverse/cpu/scf/native_integrals.h"
#include <vector>

namespace ATV::cpu::scf::internal {

// Gaussian products in canonical angular order. The original shells retain
// the caller's AO order for the output permutation.
struct RysPair {
    struct Primitive {
        double exponent, center[3], coefficient, alpha[2];
    };
    const native::ShellBlock &a, &b;
    std::vector<Primitive> products;

    RysPair(const native::ShellBlock& first, const native::ShellBlock& second,
            double schwarz);
    void accumulate(const RysPair& ket, double* out) const;
};

} // namespace ATV::cpu::scf::internal
