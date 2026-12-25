#pragma once

#include "atomiverse/cpu/scf/rys_eri.h"

namespace ATV::cpu::scf::native::internal {

/// @brief Accumulate bare Coulomb ERI derivatives for three shell centers.
/// @param A First bra shell, with center in Bohr.
/// @param B Second bra shell, with center in Bohr.
/// @param C First ket shell, with center in Bohr.
/// @param D Second ket shell, with center in Bohr.
/// @param out_a Zeroed axis-major derivative block for A, in Hartree/Bohr.
/// @param out_b Zeroed axis-major derivative block for B, in Hartree/Bohr.
/// @param out_c Zeroed axis-major derivative block for C, in Hartree/Bohr.
/// @return Nothing. Each block uses the caller's Cartesian AO order.
void rys_eri_block_deriv_abc(const ShellBlock& A, const ShellBlock& B,
                             const ShellBlock& C, const ShellBlock& D,
                             double* out_a, double* out_b, double* out_c);

} // namespace ATV::cpu::scf::native::internal
