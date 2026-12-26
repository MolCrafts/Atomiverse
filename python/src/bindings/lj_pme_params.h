#pragma once
#include "atomiverse/core/lj_pme.h"

namespace ATV::python {
// Each local driver owns its FFT plans. Only constructor arguments are shared.
struct LJPMEParams {
    std::vector<LJTypeCoeff> rows;
    double cutoff, alpha;
    std::array<int, 3> mesh;
    int order;
    longrange::LJMix mix;
    longrange::LJPart part;
    std::array<double, 3> special;

    template <class Pair>
    Pair component() const {
        return Pair{rows, cutoff, alpha, mesh, order, mix, part, special};
    }
};
} // namespace ATV::python
