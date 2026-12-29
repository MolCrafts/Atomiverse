/// @file tests/cpu/scf/internal/fock_build_helpers.h
/// @brief One closed-shell Fock build from stored integrals, for the unit tests
///        that need orbital energies without an SCF loop.
#pragma once

#include "atomiverse/cpu/scf/dense_matrix.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

namespace atv_test::scf
{

/// @brief Fock matrix Hcore + J(P) − K(P)/2 [Hartree].
/// @param ints Integrals with the ERI tensor materialized.
/// @param P_total Total closed-shell density.
/// @return Fock matrix in the working AO basis.
inline ATV::cpu::scf::RealMatrix closed_shell_fock(const ATV::cpu::scf::internal::IntegralWorkspace& ints,
                                                   const ATV::cpu::scf::RealMatrix& P_total)
{
    ATV::cpu::scf::internal::ExactJK engine;
    engine.prepare(ints);
    ATV::cpu::scf::RealMatrix J;
    ATV::cpu::scf::RealMatrix K;
    engine.compute(P_total, J, K);
    return ints.Hcore + J - 0.5 * K;
}

} // namespace atv_test::scf
