/// @file src/cpu/semiempirical/dftb2_forces_spin.h
/// @brief Density and overlap derivative of an unrestricted Gamma state.
#pragma once

#include "dftb2_scf.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Start m at the alpha Pulay contribution -W_alpha [eV]. A term can then
/// use both spin densities before the same pass forms P and finishes dE/dS.
inline void spin_force_densities(const ScfPotential& v, ScfTerms terms, linalg::RealMatrix& alpha,
                                 const linalg::RealMatrix& beta, linalg::RealMatrix& m, const linalg::RealMatrix& wb)
{
    for (const auto* term : terms)
        term->add_spin_overlap_gradient(alpha, beta, m);

    const int n = static_cast<int>(v.alpha.size());
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            m(i, j) = 0.5 * (alpha(i, j) * (v.alpha[i] + v.alpha[j]) + beta(i, j) * (v.beta[i] + v.beta[j])) + m(i, j) -
                      wb(i, j);
            alpha(i, j) += beta(i, j);
        }
    }
}

} // namespace ATV::cpu::semiempirical::internal::dftb2
