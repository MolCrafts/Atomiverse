/// @file cpu/scf/ghf.h
/// @brief Generalized Hartree–Fock (GHF) concrete mean-field method — real
///        two-component spinor orbitals, noncollinear spin.
#pragma once

#include <string>

#include "atomiverse/cpu/scf/mean_field_method.h"
#include <string_view>

namespace ATV::cpu::scf
{

/// @brief Generalized Hartree–Fock — the mean-field method whose molecular
///        orbitals are two-component real spinors φ_i = (φ_i^α; φ_i^β), each
///        component a full AO expansion, so the spin quantization axis may
///        vary in space (noncollinear magnetism). The density and Fock
///        matrices are 2n×2n with 2×2 spin blocks; the Coulomb term sees
///        only the charge density P^αα + P^ββ while the exchange acts on all
///        four blocks: F^{σσ'} = δ_{σσ'}(h + J[P^αα+P^ββ]) − K[P^{σσ'}].
///
/// GHF removes the last spin constraint of the series RHF → UHF → ROHF → GHF (Fukutome's
/// classification of the eight broken-symmetry HF classes:
/// Int. J. Quantum Chem. 20, 955 (1981), DOI 10.1002/qua.560200502; general
/// spin orbitals: Helgaker–Jørgensen–Olsen, *Molecular Electronic-Structure
/// Theory*, §10). Without spin–orbit terms every UHF solution is a GHF
/// stationary point, so on spin-unfrustrated systems the GHF minimum is
/// collinear and E_GHF = E_UHF; only spin-frustrated systems (e.g. the equilateral H3
/// triangle) gain energy through a noncollinear spin arrangement.
///
/// The initial guess must break collinearity explicitly
/// (`set_guess_spin_rotation`): a collinear guess is preserved by the SCF map,
/// and DIIS then converges onto the collinear UHF stationary point — a
/// saddle on frustrated systems.
///
/// Real algebra only (planar noncollinear spin; no complex
/// coefficients, no spin–orbit coupling). Analytic nuclear gradients are
/// supported via the spinor energy-weighted density and the unsymmetrized
/// four-block exchange contraction (`calc_forces()`). Use `MP2{ghf}.calc_energy(frame)`
/// for all-electron canonical correlation. Unsupported options include
/// FCI, SOSCF, a level shift, EDIIS/ADIIS mixers,
/// the ASPC predictor, density fitting and non-Hcore initial guesses.
/// Direct J is the default. Coulomb::CFMM corrects the spin-summed J only.
/// Exchange remains exact, including nonsymmetric spin blocks. Analytic
/// forces use exact integral derivatives at the converged density.
class GHF : public MeanFieldMethod<GHF>
{
  public:
    /// @brief Electrons N; the aufbau fills the lowest N of the 2n spinors.
    [[nodiscard]] int n_electrons() const { return n_alpha_; }

    /// @brief Spatial Coulomb matrix from the last physical spinor Fock build.
    /// @return Owned AO matrix [Hartree] for the density before the final orbital update.
    /// @throws std::logic_error if no converged result is available.
    [[nodiscard]] RealMatrix coulomb_matrix() const;

    /// @brief Angle between the local moments of successive AOs in the initial guess.
    ///
    /// The guess is ½P_c⊗1₂ plus a full-strength moment on each AO μ along
    /// (sin θ_μ, 0, cos θ_μ) in the x-z spin plane, θ_μ = angle·μ. With 0 the
    /// moments are parallel, the SCF map keeps them so, and the run ends on a
    /// collinear UHF stationary point — a saddle on frustrated systems. Those
    /// want the angle of their geometry (2π/3 for the equilateral H3 triangle).
    /// @param angle [radians], finite.
    void set_guess_spin_rotation(double angle);
    /// @brief Rotation of the guess moments [radians].
    [[nodiscard]] double guess_spin_rotation() const { return guess_spin_rotation_; }

    /// @brief Construct GHF (Hcore guess, 0.7 damping, DIIS 6 vectors from
    ///        iteration 5, energy tolerance 1e-8 Ha, automatic exact J/K, no
    ///        nested-force write).
    /// @param basis Basis set.
    /// @param n_electrons Total electrons N (dimensionless, > 0).
    /// @throws std::invalid_argument when n_electrons is not positive.
    GHF(BasisSet basis, int n_electrons);
    [[nodiscard]] std::string_view name() const { return "ghf"; }

  private:
    double guess_spin_rotation_ = 0.2;
};

} // namespace ATV::cpu::scf
