#pragma once

#include "atomiverse/cpu/scf/internal/integrals.h"

namespace atv_test {
// PySCF 2.15.1, tools/pyscf_oracle/pin_rhf_fixed_density.py. Translating
// perpendicular to the bond preserves its length exactly in binary64.
struct FixedHeH {
    ATV::cpu::Frame frame{2};
    ATV::cpu::linalg::RealMatrix occupied{{0.8954734291312286},
                                          {0.19661681414214172}};
    FixedHeH() {
        frame.span(ATV::kAtom_atomic_number)[0] = 2;
        frame.span(ATV::kAtom_atomic_number)[1] = 1;
        frame.span(ATV::kAtom_x)[1] = 0.9;
        for (int a = 0; a < 2; ++a)
            frame.span(ATV::kAtom_y)[a] = 177.0;
        frame.box = ATV::cpu::Box::cubic(500.);
    }
};
} // namespace atv_test
