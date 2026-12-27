/// @file cpu/scf/internal/level_shift.cpp
/// @brief Saunders–Hillier virtual-orbital level shift implementation.
/// PySCF 2.15.1 scf/hf.py:805-825 and scf/uhf.py:get_fock, Apache-2.0.
/// Copyright 2014-2020 The PySCF Developers. All Rights Reserved.

#include "atomiverse/cpu/scf/internal/level_shift.h"

#include <cmath>

#include "atomiverse/cpu/linalg/internal/cdiis_product.h"
#include <limits>
#include <stdexcept>

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {

RealMatrix apply_level_shift(const RealMatrix& F, const RealMatrix& S,
                             const RealMatrix& D_occ, double lambda,
                             bool coupled_spins, RealMatrix* scratch) {
    RealMatrix out;
    apply_level_shift(F, S, D_occ, lambda, coupled_spins, scratch, out);
    return out;
}

void apply_level_shift(const RealMatrix& F, const RealMatrix& S,
                       const RealMatrix& D_occ, double lambda,
                       bool coupled_spins, RealMatrix* scratch,
                       RealMatrix& out) {
    if (&out == &F || &out == &S || &out == &D_occ || &out == scratch)
        throw std::invalid_argument("level shift: output must be independent");
    if (std::abs(lambda) * (coupled_spins ? 2.0 : 1.0)
        <= kLevelShiftSkipThreshold) {
        out = F;
        return;
    }
    const auto size = S.shape(0);
    if (!size || S.shape(1) != size || F.shape() != S.shape()
        || D_occ.shape() != S.shape()
        || size > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument(
            "level shift: incompatible square AO matrices");
    if (scratch == &F || scratch == &S || scratch == &D_occ)
        throw std::invalid_argument(
            "level shift: scratch must not alias an input");
    RealMatrix local;
    RealMatrix& sd = scratch ? *scratch : local;
    sd.resize(S.shape());
    out.resize(F.shape());
    const int n = static_cast<int>(S.shape(0));
    // hf.level_shift: reduce(lib.dot,(S,D_occ,S)), same association.
    linalg::internal::cdiis_product('N', 'N', n, n, n, S.data(), n,
                                    D_occ.data(), n, sd.data(), n);
    linalg::internal::cdiis_product('N', 'N', n, n, n, sd.data(), n, S.data(),
                                    n, out.data(), n);
    for (std::size_t i = 0; i < out.size(); ++i)
        out.data()[i] = F.data()[i] + lambda * (S.data()[i] - out.data()[i]);
}

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
