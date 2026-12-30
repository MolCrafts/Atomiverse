/// @file cpu/scf/uks.h
/// @brief Unrestricted Kohn–Sham (UKS) concrete mean-field method.
#pragma once

#include <string>

#include "atomiverse/cpu/scf/delta_scf.h"
#include "atomiverse/cpu/scf/mean_field_method.h"
#include <string_view>

namespace ATV::cpu::scf
{

/// @brief Unrestricted Kohn–Sham — Kohn–Sham density-functional theory with
///        independent spatial orbitals for the spin-up (α) and spin-down (β)
///        electrons, for open-shell / spin-polarized systems.
class UKS : public MeanFieldMethod<UKS>
{
  public:
    /// @brief Alpha (spin-up) electrons.
    [[nodiscard]] int n_alpha() const { return n_alpha_; }
    /// @brief Beta (spin-down) electrons.
    [[nodiscard]] int n_beta() const { return n_beta_; }
    /// @brief Exchange–correlation functional.
    [[nodiscard]] xc::XCType xc() const { return xc_type_; }

    /// @brief Construct UKS (Hcore guess, DIIS 6 vectors,
    ///        energy tolerance 1e-8 Ha; damping is 0 for WB97M and 0.5 otherwise).
    /// @param basis Basis set.
    /// @param n_alpha Spin-up electrons.
    /// @param n_beta  Spin-down electrons.
    /// @param xc      Exchange–correlation functional.
    /// @param charge  Molecular charge [e].
    UKS(BasisSet basis, int n_alpha, int n_beta, xc::XCType xc = xc::XCType::LSDA, int charge = 0);
    /// @brief Construct with an immutable external semi-local CPU XC provider.
    /// @param basis Gaussian basis. @param functional Batched XC provider.
    /// @param charge Molecular charge [e].
    /// @param n_alpha Alpha electrons. @param n_beta Beta electrons.
    UKS(BasisSet basis, int n_alpha, int n_beta, std::shared_ptr<const ATV::electronic::XcFunctional> functional,
        int charge = 0);
    [[nodiscard]] std::string_view name() const { return "uks"; }

    /// @brief Solve a vertical spin-conserving excitation with a frozen IMOM reference.
    /// @pre At least one alpha orbital must be occupied, including for beta promotions.
    /// @param frame Molecular geometry, receives accepted excited energy.
    /// @param from Zero-based occupied MO index.
    /// @param to Zero-based virtual MO index.
    /// @param spin Ground-state spin channel for both indices (default alpha).
    /// @return Total energies [Ha], gap [eV] and occupied projections.
    DeltaScfResult delta_scf(Frame& frame, int from, int to,
                             SlaterDeterminant::Spin spin = SlaterDeterminant::Spin::alpha);
};

} // namespace ATV::cpu::scf
