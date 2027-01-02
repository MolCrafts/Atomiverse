/// @file src/cpu/semiempirical/dftb2_forces_restricted.h
/// @brief Overlap derivative of a restricted Gamma state.
#pragma once

#include "dftb2_scf.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Replace the energy-weighted density by dE/dS [eV]. Thermal molecular
/// orbitals supply the weighted density in Hartree.
inline void restricted_overlap_gradient(const ScfPotential& v, ScfTerms terms, const linalg::RealMatrix& p,
                                        linalg::RealMatrix& m, double unit)
{
    const int n = static_cast<int>(v.alpha.size());
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
            m(i, j) = 0.5 * p(i, j) * (v.alpha[i] + v.alpha[j]) - unit * m(i, j);
    }
    for (const auto* term : terms)
        term->add_overlap_gradient(p, m);
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
