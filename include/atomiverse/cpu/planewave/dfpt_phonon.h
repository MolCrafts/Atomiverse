/// @file cpu/planewave/dfpt_phonon.h
/// @brief DFPT phonons for the plane-wave method (Γ and finite q; CPU).
///
/// Analytic dynamical matrix from density-functional perturbation theory
/// (self-consistent Sternheimer response), without finite displacements. Pure LSDA **or pure GGA**
/// (PBE, PBEsol, revPBE, RPBE, BLYP)
/// with a UPF norm-conserving pseudopotential. **Fixed occupations** or
/// **metallic smearing** (restricted or collinear spin) (`PW::set_smearing` with
/// Fermi–Dirac or Gaussian and `PW::set_extra_bands`) at
/// Γ, commensurate finite \(\mathbf{q}\), and **direct** finite-\(q\)
/// Sternheimer. **Collinear spin** (`PW::set_spin`) is supported
/// at Γ, commensurate finite \(\mathbf{q}\) (supercell Γ path), and
/// **incommensurate** \(\mathbf{q}\) (direct Sternheimer) with fixed
/// occupations or metallic smear: spin-resolved response with spinor
/// \(f\in[0,1]\) and a spin XC kernel (local \(f_{\mathrm{xc}}^{\sigma\sigma'}\)
/// for LDA; FD of `XCBuilder::step_spin` for GGA). **Partially filled bands**
/// need the restricted response at Γ or at a commensurate \(\mathbf{q}\).
/// Collinear spin and the direct finite-\(q\) Sternheimer accept smearing only
/// while every band is full or empty. Hybrids are rejected. Signed Methfessel–Paxton
/// response requires restricted Γ and order 1, 2 or 3. The
/// default q = 0 is the Γ path. Finite \(\mathbf{q}\) that is
/// **commensurate** with a small supercell (e.g. \(X=(1/2,0,0)\) →
/// \(2\times1\times1\)) is evaluated as Γ-DFPT on that supercell plus IFC
/// Fourier (exactly equivalent for rational \(q\)). **Incommensurate** (or
/// oversize-supercell) \(\mathbf{q}\) uses the direct finite-\(q\) Sternheimer
/// assembly (`internal::dfpt_q_force_constants`) on the primitive cell
/// (restricted fixed-occ / smear, collinear spin fixed-occ or spin+smear).
/// GGA \(K_{\mathrm{xc}}\) is the second functional derivative of the same
/// `XCBuilder` operator used in the ground-state SCF (central FD of
/// \(V_{\mathrm{xc}}[n]\) or `step_spin`); pure LDA keeps a local
/// \(f_{\mathrm{xc}}\) table.
/// The `set_*` functions choose q and tune the response.
///
/// Reference: Baroni, de Gironcoli, Dal Corso, Giannozzi,
/// *Rev. Mod. Phys.* **73**, 515 (2001).
///
/// @code
///   cpu::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("Si.upf")}, /*ecut_ry=*/15.0,
///                  cpu::xc::XCType::PBE}; // pure GGA kernel OK
///   pw.set_k_points({{2, 2, 2}, /*gamma_centered=*/true});
///
///   cpu::pw::DfptPhonon dfpt;
///   dfpt.set_q({0.3, 0.0, 0.0});      // incommensurate along Γ–X
///   auto r = dfpt.compute(pw, frame); // ω [cm⁻¹] at q
/// @endcode
#pragma once

#include <array>
#include <optional>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw.h"

namespace ATV::cpu::pw
{

/// @brief Result of a DFPT phonon calculation (Γ or finite q).
///
/// Frame purity: spectra and force constants live here, never on Frame.
struct DfptPhononResult
{
    /// @brief Wavenumbers [cm⁻¹], length `3N`, ascending; imaginary modes
    ///        (λ < 0) are reported as negative values.
    xt::xtensor<double, 1> frequencies;

    /// @brief Real part of the Cartesian force-constant matrix [eV/Å²],
    ///        shape `[3N, 3N]`, index `3·I + α`. At Γ this is the full
    ///        (symmetric) matrix; at finite q it is \(\mathrm{Re}\,C(q)\).
    ///        The commensurate path publishes the raw IFC Fourier sum;
    ///        frequencies use its Hermitian part.
    xt::xtensor<double, 2> force_constants;

    /// @brief Imaginary part of \(C(q)\) [eV/Å²], shape `[3N, 3N]`.
    ///        Zero (to roundoff) at Γ.
    xt::xtensor<double, 2> force_constants_imag;

    /// @brief Whether the ground-state SCF converged.
    bool scf_converged = false;

    /// @brief Whether every one of the `3N` response SCFs converged.
    /// The Γ solver also requires all inner CG solves to converge for
    /// restricted smearing. This includes the commensurate
    /// supercell Γ path. For direct finite-q calculations, check
    /// the log for CG warnings even when this flag is true.
    bool response_converged = false;

    /// @brief Max |C − C†|/2 before Hermitian projection [eV/Å²].
    ///        Commensurate q includes both supercell and raw Fourier asymmetry.
    double max_asymmetry = 0;

    /// @brief Atoms in the cell.
    int n_atoms = 0;
};

/// @brief DFPT phonon calculator over a `PW` ground state (Γ or finite q).
///
/// `compute` runs one ground-state SCF, then `3N` self-consistent
/// Sternheimer responses at `q_frac`, and diagonalizes the mass-weighted
/// Hermitian dynamical matrix (masses from the IUPAC table by atomic
/// number, the same convention as `cpu::vib`). All workspace is private
/// and rebuilt per call; the input Frame is not mutated.
class DfptPhonon
{
  public:
    /// @brief Phonon wavevector (default Γ). Rational values with a supercell
    ///        product ≤ 8 use the commensurate Γ-supercell path; others use
    ///        the direct finite-\(q\) Sternheimer on the primitive cell.
    /// @param q_frac Fractional crystal coordinates of the simulation cell.
    /// @throws std::invalid_argument when a component is not finite.
    void set_q(std::array<double, 3> q_frac);
    /// @brief Phonon wavevector in fractional crystal coordinates.
    [[nodiscard]] const std::array<double, 3>& q_frac() const { return q_frac_; }

    /// @brief Convergence of each response SCF.
    /// @param tol L2 change of the response density [electrons/Bohr³ per Bohr,
    ///        volume-weighted grid norm], > 0. Default 1e-8.
    /// @throws std::invalid_argument when @p tol is not finite and > 0.
    void set_convergence(double tol);
    /// @brief Response-density tolerance per perturbation.
    [[nodiscard]] double tol() const { return tol_; }

    /// @brief Cap on the response SCF iterations per perturbation.
    /// @param max_iter >= 1. Default 80.
    /// @throws std::invalid_argument when @p max_iter < 1.
    void set_max_iter(int max_iter);
    /// @brief Response SCF iteration cap per perturbation.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief Inner conjugate-gradient solves of the Sternheimer equations.
    /// @param max_iter Iterations per solve, >= 1. Default 200.
    /// @param tol Relative residual, > 0. Unset, it is 1/100 of `tol()`.
    /// @throws std::invalid_argument for a value outside its range.
    void set_cg(int max_iter, std::optional<double> tol = {});
    /// @brief Relative CG residual tolerance.
    [[nodiscard]] double cg_tol() const { return cg_tol_.value_or(1e-2 * tol_); }
    /// @brief CG iteration cap.
    [[nodiscard]] int cg_max_iter() const { return cg_max_iter_; }

    /// @brief Pulay mixing of the response density. The history comes from
    ///        `PW::set_mixing` of the ground-state method.
    /// @param fraction Mixed part of the residual in (0, 1]. Default 0.5.
    /// @throws std::invalid_argument when @p fraction is outside (0, 1].
    void set_mixing(double fraction);
    /// @brief Mixing fraction of the response density.
    [[nodiscard]] double mix_beta() const { return mix_beta_; }

    /// @brief DFPT phonons at `q_frac` for the geometry in `frame`.
    ///
    /// Throws `std::invalid_argument` unless the functional is pure LSDA or
    /// pure GGA (`hybrid_exchange_fraction == 0`). The NC provider is shared
    /// with the method's SCF, force and stress operators. Partially filled
    /// bands are rejected for collinear spin and for direct finite-\(q\).
    /// Methfessel–Paxton requires restricted Γ and order 1, 2 or 3.
    /// Converge the empty tail with `PW::set_extra_bands`.
    /// The response conserves charge across the electronic k mesh.
    ///
    /// @param method Plane-wave method, not changed.
    /// @param frame  Atom positions [Å], types (Z), simulation cell.
    /// @return Owned result with ω [cm⁻¹] and force constants [eV/Å²].
    /// @throws std::runtime_error if the frozen eigenpairs fail the normalization
    /// or residual checks before the response iterations begin.
    [[nodiscard]] DfptPhononResult compute(const PW& method, const cpu::Frame& frame) const;

  private:
    std::array<double, 3> q_frac_{};
    double tol_ = 1e-8;
    int max_iter_ = 80;
    std::optional<double> cg_tol_;
    int cg_max_iter_ = 200;
    double mix_beta_ = 0.5;
};

} // namespace ATV::cpu::pw
