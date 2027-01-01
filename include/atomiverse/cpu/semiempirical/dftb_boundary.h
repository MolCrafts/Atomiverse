/// @file cpu/semiempirical/dftb_boundary.h
/// @brief Boundary conditions for tight-binding Hamiltonians.
#pragma once

namespace ATV::cpu::semiempirical
{

/// @brief Boundary treatment of the DFTB2 Hamiltonian and its SCC kernel.
///
/// An isolated molecule and a supercell are **different Hamiltonians**, not an
/// approximation of one another — under `lattice` the second-order term carries
/// the Ewald-summed \(1/R\) interaction of every periodic image, which does not
/// vanish for a neutral cell because the charge distribution still has a
/// dipole.
enum class DftbBoundary
{
    /// Isolated molecule: no lattice images anywhere in \(H^0\), \(S\),
    /// \(\gamma\) or the repulsive.
    cluster = 0,
    /// 3-D lattice: image-summed \(H^0\)/\(S\)/repulsive inside the SK cutoff
    /// and an **Ewald-summed** \(\gamma\).
    lattice = 1,
};

} // namespace ATV::cpu::semiempirical
