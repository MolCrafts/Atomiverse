/// @file src/cpu/semiempirical/td_dftb2_kmesh.h
/// @brief Accepted restricted Bloch orbitals for a single vertical response.
#pragma once

#include "dftb2_scc.h"

#include "atomiverse/cpu/semiempirical/td_dftb2.h"

namespace ATV::cpu::semiempirical::internal::dftb2
{

struct BlochOrbitals
{
    std::vector<CplxMatrix> coefficients;
    std::vector<CplxMatrix> overlap;
    std::vector<std::vector<double>> energies_ev;
};

/// Solve the q=0 Casida problem for all active pairs in the unfolded mesh.
void solve_bloch_casida(TdDftbResult& out, int n_states, int pairs_per_k, const SccResult& gs,
                        const BlochOrbitals& orbitals, const std::vector<int>& ao0, const GammaLattice& gamma,
                        const std::vector<double>& spin_w_ev);

} // namespace ATV::cpu::semiempirical::internal::dftb2
