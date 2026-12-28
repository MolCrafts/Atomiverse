/// @file cpu/scf/roks.h
/// @brief Restricted open-shell Kohn–Sham (ROKS) concrete mean-field method —
///        Roothaan effective-Fock coupling on an unrestricted KS Fock pair
///        (canonical, Guest–Saunders convention).
#pragma once

#include <string>

#include "atomiverse/cpu/scf/mean_field_method.h"
#include <string_view>

namespace ATV::cpu::scf
{

/// @brief Restricted open-shell Kohn–Sham — the spin-pure open-shell
///        density-functional method: ONE set of spatial orbitals (closed /
///        open / virtual three-space) with `n_alpha ≥ n_beta` split
///        occupation, so ⟨S²⟩ equals S(S+1) exactly (no UKS spin
///        contamination). The Fock pair is the unrestricted KS build
///        (J + Vxc_σ ± hybrid exchange) coupled into one Roothaan
///        effective Fock by `RohfCoupleStage` before a single
///        restricted-style diagonalization (C_β = C_α).
///
/// Energy is the coupling-free unrestricted KS functional evaluated on the
/// split-occupation density (E_one + E_J + E_x + E_xc + V_nn) [Hartree] —
/// same functional as UKS at the constrained RO density.
///
/// **Convention (binding):** F_eff uses the same projector assembly as ROHF
/// (Guest–Saunders). Total energy is portable; orbital energies are
/// convention-bound.
///
/// Analytic nuclear forces are supported (`calc_forces()`): ROHF-style
/// energy-weighted density W = O_a F_a O_a + O_b F_b O_b on the KS spin Focks,
/// plus the unrestricted KS J/K and XC grid gradient path. Not yet supported
/// (throws, no fallback): `mp2()`, `fci()`, `soscf`, `level_shift`, density
/// fitting.
///
/// References: Roothaan, Rev. Mod. Phys. 32, 179 (1960); Guest & Saunders,
/// Mol. Phys. 28, 819 (1974); Tsuchimochi & Scuseria, J. Chem. Phys. 133,
/// 141102 (2010).
class ROKS : public MeanFieldMethod<ROKS>
{
  public:
    /// @brief Alpha (spin-up) electrons.
    [[nodiscard]] int n_alpha() const { return n_alpha_; }
    /// @brief Beta (spin-down) electrons.
    [[nodiscard]] int n_beta() const { return n_beta_; }
    /// @brief Exchange–correlation functional.
    [[nodiscard]] xc::XCType xc() const { return xc_type_; }

    /// @brief Construct ROKS (MINAO guess, Fine grid, 0.5 damping,
    ///        DIIS 6 vectors from iteration 1, energy tolerance 1e-8 Ha).
    /// @param basis Basis set.
    /// @param n_alpha Spin-up electrons.
    /// @param n_beta  Spin-down electrons (0 to n_alpha).
    /// @param xc      Exchange–correlation functional.
    /// @param charge  Molecular charge [e].
    /// @throws std::invalid_argument for electron counts out of range.
    ROKS(BasisSet basis, int n_alpha, int n_beta, xc::XCType xc = xc::XCType::LSDA, int charge = 0);
    [[nodiscard]] std::string_view name() const { return "roks"; }
};

} // namespace ATV::cpu::scf
