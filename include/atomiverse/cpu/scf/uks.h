/// @file cpu/scf/uks.h
/// @brief Unrestricted Kohn–Sham (UKS) concrete mean-field method.
#pragma once

#include <string>

#include "atomiverse/cpu/scf/delta_scf.h"
#include "atomiverse/cpu/scf/mean_field_method.h"

namespace ATV {
namespace cpu {
namespace scf {

/// @brief Unrestricted Kohn–Sham — Kohn–Sham density-functional theory with
///        independent spatial orbitals for the spin-up (α) and spin-down (β)
///        electrons, for open-shell / spin-polarized systems.
class UKS : public MeanFieldMethod<UKS> {
  public:
    const int n_alpha; ///< Alpha (spin-up) electrons.
    const int n_beta;  ///< Beta (spin-down) electrons.
    /// @brief Include self-consistent VV10 in standalone WB97M energies.
    bool vv10 = false;
    /// @brief Read the last converged nonlocal contribution.
    /// @return VV10 energy in Hartree, zero when disabled.
    double nonlocal_energy() const;
    const xc::XCType xc; ///< Exchange–correlation functional.

    /// @brief Construct UKS (Hcore guess, DIIS 6 vectors,
    ///        energy tolerance 1e-8 Ha; damping is 0 for WB97M and 0.5 otherwise).
    /// @param basis Basis set.
    /// @param n_alpha Spin-up electrons.
    /// @param n_beta  Spin-down electrons.
    /// @param xc      Exchange–correlation functional.
    /// @param charge  Molecular charge [e].
    UKS(BasisSet basis, int n_alpha, int n_beta,
        xc::XCType xc = xc::XCType::LSDA, int charge = 0);
    /// @brief Construct with an immutable external semi-local CPU XC provider.
    /// @param basis Gaussian basis. @param functional Batched XC provider.
    /// @param charge Molecular charge [e].
    /// @param n_alpha Alpha electrons. @param n_beta Beta electrons.
    UKS(BasisSet basis, int n_alpha, int n_beta,
        std::shared_ptr<const ATV::electronic::XcFunctional> functional,
        int charge = 0);
    std::string name() const { return "uks"; }

    /// @brief Solve a vertical alpha excitation with a frozen IMOM reference.
    /// @param frame Molecular geometry, receives accepted excited energy.
    /// @param from Zero-based occupied alpha MO index.
    /// @param to Zero-based virtual alpha MO index.
    /// @return Total energies [Ha], gap [eV] and occupied projections.
    DeltaScfResult delta_scf(Frame& frame, int from, int to);

  protected:
    /// @brief Occupation is taken directly from the `n_alpha` / `n_beta`
    ///        members; also latches the selected `xc` functional. The
    ///        electron-count argument is unused for the open-shell case.
    void resolve_occupation(int n_electrons) override;
};

} // namespace scf
} // namespace cpu
} // namespace ATV
