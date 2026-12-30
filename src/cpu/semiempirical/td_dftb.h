/// @brief Dense pair space and real-orbital response common to SCC tight binding.
#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/linalg/matrix.h"
#include "atomiverse/cpu/semiempirical/td_dftb2.h"

namespace ATV::cpu::semiempirical::internal
{
/// Populate frontier pairs after checking the full mesh size. Return pairs per point.
int select_casida_pairs(TdDftbResult& out, int n_states, int n_occ, int n_ao, int n_occ_window, int n_virt_window,
                        std::array<int, 3> mesh = {1, 1, 1});

/// Real orbitals, whole positions in Å and a symmetric atom kernel and orbital energies in eV.
void solve_real_casida(TdDftbResult& out, int n_states, const Frame& whole, const std::vector<int>& ao0,
                       const linalg::RealMatrix& overlap, const linalg::RealMatrix& coefficients,
                       const linalg::RealVector& eps_ev, std::span<const double> kernel_ev,
                       std::span<const double> spin_w_ev = {});
} // namespace ATV::cpu::semiempirical::internal
