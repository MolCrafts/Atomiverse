/// @file src/cpu/semiempirical/dftb2_3ob_result.h
/// @brief Energy and orbitals of the converged 3ob solution.
#pragma once

#include "atomiverse/cpu/linalg/matrix.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

/// Converged solution of the 3ob charge loop.
struct Scc3obResult
{
    double energy_ha = 0;
    /// Σ_i n_i ε_i [Ha], the band energy.
    double e_band_ha = 0;
    /// ½ Σ_AB γ_AB Δq_A Δq_B [Ha], the SCC energy.
    double e_scc_ha = 0;
    /// Pair repulsive sum [Ha].
    double e_rep_ha = 0;
    double residual = 0;
    int iterations = 0;
    const linalg::RealMatrix* C = nullptr;
    const linalg::RealVector* eps = nullptr;
    int n_occ = 0;
};

} // namespace ATV::cpu::semiempirical::internal::dftb2
