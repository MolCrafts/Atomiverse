/// @file cpu/scf/almo_eda.h
/// @brief First-generation absolutely localized molecular orbital energy decomposition.
#pragma once

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"

namespace ATV::cpu::scf
{
/// @brief Fixed-geometry RHF levels including nuclear repulsion and their differences [Hartree].
struct AlmoEDAResult
{
    double e0;        ///< Sum of the isolated monomer energies [Hartree].
    double e_product; ///< Product without interfragment exchange [Hartree].
    double e_frozen;  ///< Normalized frozen determinant [Hartree].
    double e_block;   ///< Fragment-local stationary determinant [Hartree].
    double e_relaxed; ///< Unconstrained dimer [Hartree].
    int iterations;   ///< Number of constrained SCF energy evaluations.
    double residual;  ///< Final allowed orbital gradient norm [Hartree].

    /// @brief Classical interaction of unrelaxed charge distributions [Hartree].
    [[nodiscard]] double electrostatic() const { return e_product - e0; }
    /// @brief Cost of antisymmetrization [Hartree].
    [[nodiscard]] double pauli() const { return e_frozen - e_product; }
    /// @brief Relaxation within fragment bases [Hartree].
    [[nodiscard]] double polarization() const { return e_block - e_frozen; }
    /// @brief Relaxation into the full basis, including basis sharing [Hartree].
    [[nodiscard]] double charge_transfer() const { return e_relaxed - e_block; }
    /// @brief Frozen interaction [Hartree].
    [[nodiscard]] double frozen_interaction() const { return e_frozen - e0; }
    /// @brief Uncorrected interaction [Hartree].
    [[nodiscard]] double interaction() const { return e_relaxed - e0; }
};

/// @brief ALMO decomposition of two neutral closed-shell molecules at fixed geometry.
class AlmoEDA
{
  public:
    /// @brief Configure all three RHF calculations and the constrained SCF.
    /// @param basis All-electron Gaussian basis.
    /// @param tol Energy change [Hartree] and residual tolerance in atomic units.
    /// @param max_iter Iteration cap per calculation.
    explicit AlmoEDA(BasisSet basis, double tol = 1e-11, int max_iter = 200);
    /// @brief Decompose the raw interaction without modifying the Frame.
    /// @param frame Atomic numbers and positions in Frame units, atoms.group_mask 1 or 2.
    /// @return Total levels and differences in Hartree, with constrained SCF diagnostics.
    [[nodiscard]] AlmoEDAResult calc_energy(const Frame& frame) const;
    /// @brief Gaussian basis.
    [[nodiscard]] BasisSet basis() const { return basis_; }
    /// @brief Convergence tolerance in atomic units.
    [[nodiscard]] double tol() const { return tol_; }
    /// @brief Iteration cap for each leg.
    [[nodiscard]] int max_iter() const { return max_iter_; }

  private:
    BasisSet basis_;
    double tol_;
    int max_iter_;
};
} // namespace ATV::cpu::scf
