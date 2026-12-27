/// @file cpu/scf/internal/level_shift.h
/// @brief internal::apply_level_shift — Saunders–Hillier virtual-orbital
///        level shift F' = F + λ(S − S·D_occ·S).
///
/// **Internal SCF helper.** Free-function math operation following the
/// `linalg::diis_error` precedent: not a Component, never registered
/// into a Plan, not included from facade-public headers (tests may).
///
/// Spectral effect: with D_occ idempotent w.r.t. S (D_occ·S·D_occ = D_occ),
/// and an occupied subspace invariant under the generalized Fock operator,
/// the generalized eigenvalues of F' shift every VIRTUAL orbital up by
/// exactly λ while the occupied ones are untouched — widening the
/// HOMO–LUMO gap and damping occupied/virtual oscillation.
///
/// Reference: V. R. Saunders & I. H. Hillier, Int. J. Quantum Chem. 7, 699
/// (1973), DOI 10.1002/qua.560070407. As in PySCF, DIIS extrapolates
/// the unshifted Fock before the level shift and diagonalization. Atomiverse
/// damps the resulting density only while DIIS is inactive.
/// PySCF 2.15.1 scf/hf.py:805-825 and scf/uhf.py:get_fock, Apache-2.0.
/// Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
#pragma once

#include <cmath>

#include "atomiverse/cpu/scf/dense_matrix.h"

namespace ATV {
namespace cpu {
namespace scf {
namespace internal {

/// @brief PySCF get_fock threshold [Hartree].
constexpr double kLevelShiftSkipThreshold = 1e-4;

/// @brief Test the shift magnitude summed over the spin channels.
/// @param lambda Shared level shift [Hartree].
/// @param coupled_spins Count both spin channels for unrestricted methods.
/// @return Whether the shift exceeds the PySCF threshold.
inline bool level_shift_active(double lambda, bool coupled_spins) {
    return std::abs(lambda) * (coupled_spins ? 2.0 : 1.0)
           > kLevelShiftSkipThreshold;
}

/// @brief Apply the virtual-orbital level shift F + λ(S − S·D_occ·S).
/// @param F      Fock matrix [Hartree], n × n.
/// @param S      Overlap matrix (dimensionless), n × n.
/// @param D_occ  Input density (RHF: P/2 — occupancy-1
///               convention, matching PySCF's `dm*0.5`; UHF: the per-spin
///               P_sigma, dimensionless), n × n.
/// @param lambda Level shift λ [Hartree]. |λ| <= 1e-4 is a strict no-op
///               in restricted mode; coupled mode uses the joint-spin threshold.
/// @param coupled_spins Apply the UHF get_fock joint threshold (2*abs(lambda)>1e-4
///        for a shared shift), rather than the restricted threshold.
/// @param scratch Optional reusable n by n product buffer; must not alias inputs.
/// @return Shifted Fock matrix [Hartree], n × n.
RealMatrix apply_level_shift(const RealMatrix& F, const RealMatrix& S,
                             const RealMatrix& D_occ, double lambda,
                             bool coupled_spins = false,
                             RealMatrix* scratch = nullptr);

/// @brief Write the shifted Fock into reusable storage.
/// @copydetails apply_level_shift(const RealMatrix&, const RealMatrix&, const RealMatrix&, double, bool, RealMatrix*)
/// @param out Output [Hartree], distinct from inputs and scratch.
void apply_level_shift(const RealMatrix& F, const RealMatrix& S,
                       const RealMatrix& D_occ, double lambda,
                       bool coupled_spins, RealMatrix* scratch,
                       RealMatrix& out);

} // namespace internal
} // namespace scf
} // namespace cpu
} // namespace ATV
