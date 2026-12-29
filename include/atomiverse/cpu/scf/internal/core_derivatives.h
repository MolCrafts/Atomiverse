/// @file cpu/scf/internal/core_derivatives.h
/// @brief Kinetic, attraction and overlap derivatives of one shell pair, Bohr and Hartree.
#pragma once
#include "atomiverse/cpu/scf/native_integrals.h"
#include <vector>

namespace ATV::cpu::scf::internal
{
/// @brief One Cartesian block of the core Hamiltonian with every center derivative.
///
/// Component order: T, V, dT/dA (xyz), dT/dB, dV/dA, dV/dB, then dV/dC (xyz) of
/// each nucleus as the operator center. A nucleus is a center of its own, also
/// where it coincides with a shell.
/// @param bra Shell of the center A.
/// @param ket Shell of the center B.
/// @param nuclei Effective ionic charges and positions [Bohr]; charge 0 for a ghost.
/// @param[out] out (14 + 3 * nuclei.size()) * bra.n_cart * ket.n_cart values [Ha, Ha/Bohr], overwritten.
/// @param[out] overlap Optional: dS/dA (xyz), 3 * bra.n_cart * ket.n_cart values [1/Bohr], overwritten.
void core_derivative_pair(const native::ShellBlock& bra, const native::ShellBlock& ket,
                          const std::vector<native::Atom>& nuclei, double* out, double* overlap = nullptr);
} // namespace ATV::cpu::scf::internal
