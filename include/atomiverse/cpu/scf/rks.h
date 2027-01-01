/// @file cpu/scf/rks.h
/// @brief Restricted Kohn–Sham (RKS) concrete mean-field method.
#pragma once

#include <string>

#include "atomiverse/cpu/scf/mean_field_method.h"
#include <string_view>

namespace ATV::cpu::scf
{

/// @brief Restricted Kohn–Sham — Kohn–Sham density-functional theory (a
///        non-interacting orbital reference plus an exchange–correlation
///        functional that supplies the many-body effects) in its closed-shell
///        form, with spin-up (α) and spin-down (β) electrons sharing one set of
///        spatial orbitals. Defaults to the PBE functional on the Fine
///        integration grid.
class RKS : public MeanFieldMethod<RKS>
{
  public:
    /// @brief Exchange–correlation functional.
    [[nodiscard]] xc::XCType xc() const { return xc_type_; }

    /// @brief Construct RKS (automatic guess, no damping, Fine grid,
    ///        energy tolerance 1e-9 Ha).
    /// @param basis Basis set.
    /// @param xc Functional (e.g. LSDA, PBE, BLYP, B3LYP, PBE0, CAMB3LYP,
    ///           B2PLYP). For double hybrids, `MP2{rks}` with
    ///           `os_scale = ss_scale = xc::hybrid_pt2_fraction(xc)` supplies the
    ///           PT2 term (KS SCF alone is not the full energy).
    /// @param charge Molecular charge [e].
    RKS(BasisSet basis, xc::XCType xc, int charge = 0);
    /// @brief Construct with an immutable external semi-local CPU XC provider.
    /// @param basis Gaussian basis. @param functional Batched XC provider.
    /// @param charge Molecular charge [e].
    RKS(BasisSet basis, std::shared_ptr<const ATV::electronic::XcFunctional> functional, int charge = 0);
    [[nodiscard]] std::string_view name() const { return "rks"; }

    /// @brief Electron count integrated on the last physical XC grid.
    /// @return Numerical count [electrons]. Requires a converged result.
    double grid_electrons() const;

    /// @brief Integrated semilocal XC contribution, excluding exact exchange and VV10.
    /// @return Grid energy [Hartree]. Requires a converged result.
    double grid_xc_energy() const;

  protected:
    /// @brief Closed-shell occupation (n_alpha = n_beta = n_electrons / 2);
    ///        also latches the selected `xc` functional into the method state.
    void resolve_occupation(int n_electrons) override;
};

} // namespace ATV::cpu::scf
