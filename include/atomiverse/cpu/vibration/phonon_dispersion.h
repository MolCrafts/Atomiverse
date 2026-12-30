/// @file cpu/vibration/phonon_dispersion.h
/// @brief Fourier phonon dispersion \(\omega(\mathbf{q})\) from supercell IFCs.
///
/// Takes the Cartesian force-constant matrix of an \(n_a\times n_b\times n_c\)
/// supercell (as produced by `cpu::vib::Phonon`, atom order =
/// `expand_supercell`) and builds the mass-weighted dynamical matrix of the
/// **unit cell** at arbitrary fractional \(\mathbf{q}\):
///
/// \[
///   D_{\alpha\beta}(\kappa\kappa';\mathbf{q})
///     = \frac{1}{\sqrt{m_\kappa m_{\kappa'}}}
///       \sum_{\ell'}
///       \Phi_{\alpha\beta}(0\kappa,\,\ell'\kappa')
///       \,e^{2\pi i\mathbf{q}\cdot\mathbf{R}_{\ell'}} .
/// \]
///
/// \(\Phi\) is converted eV/Å² → Hartree/Bohr² with the same NIST factors as
/// `MassWeighting` / `PhononDiagonalizer`; eigenvalues become wavenumbers
/// [cm⁻¹].
///
/// @code
///   cpu::vib::Phonon phonon(/*na=*/2, /*nb=*/2, /*nc=*/2);
///   phonon.set_neighbor(...);
///   phonon.on(ATV::vib::Phase::force).add(cpu::StillingerWeber{pot});
///   phonon.build();
///   auto pr = phonon.run(unit);
///
///   cpu::vib::PhononDispersion path;
///   path.set_diamond_path(3);
///   auto r = path.compute(pr.hessian, unit, pr.na, pr.nb, pr.nc, pr.acoustic_sum_rule);
///   // r.frequencies_cm[iq][ibranch]  [cm^-1]
/// @endcode
#pragma once

#include <array>
#include <complex>
#include <optional>
#include <vector>

#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/cpu/frame/frame.h"

namespace ATV::cpu::vib
{

/// @brief Phonon dispersion spectrum on a list of fractional q-points.
///
/// Frame purity: \(\omega(\mathbf{q})\) lives here, never on Frame.
struct PhononDispersionResult
{
    /// @brief Fractional q-points (crystal coordinates of the unit cell).
    std::vector<std::array<double, 3>> qfrac;

    /// @brief Wavenumbers [cm⁻¹], layout `[iq][ibranch]`, each q ascending.
    ///        Imaginary modes (\(\lambda < 0\)) are reported negative.
    std::vector<std::vector<double>> frequencies_cm;

    /// @brief Hermitian D(q) [Hartree/Bohr²/amu], (Q,3N,3N) in atom then xyz order, if requested.
    std::optional<xt::xtensor<std::complex<double>, 3>> dynamical_matrices;

    /// @brief Dimensionless mass-weighted orthonormal columns (Q,3N,3N), in frequency order, if requested.
    /// Phases and bases within degenerate subspaces are arbitrary.
    std::optional<xt::xtensor<std::complex<double>, 3>> polarizations;

    /// @brief Atoms in the unit cell (\(N\)); number of branches is \(3N\).
    int n_atoms_unit = 0;

    /// @brief Branches per q-point (\(= 3 \times n_\mathrm{atoms\_unit}\)).
    int n_branches = 0;

    /// @brief Supercell factors used to build the IFCs.
    int na = 1;
    int nb = 1;
    int nc = 1;
};

/// @brief Fourier \(\omega(\mathbf{q})\) from a supercell Cartesian Hessian.
///
/// `compute` does **not** run forces — the caller supplies Φ from
/// `PhononResult::hessian` (or any equivalent matrix in the same atom
/// order). Empty `qfrac` at call time fills the diamond path
/// (`set_diamond_path(4)`).
class PhononDispersion
{
  public:
    /// @brief Choose the q-points.
    /// @param qfrac Fractional reciprocal coordinates (finite). An empty list
    ///        selects `set_diamond_path(4)` inside `compute`.
    /// @throws std::invalid_argument when a coordinate is not finite.
    void set_qfrac(std::vector<std::array<double, 3>> qfrac);
    /// @return Chosen q-points, empty for the default path.
    [[nodiscard]] const std::vector<std::array<double, 3>>& qfrac() const { return qfrac_; }

    /// @brief FCC/diamond high-symmetry path Γ–X–W–L–Γ–K.
    ///
    /// The path of the band structures, `cpu::electronic::fcc_band_path`.
    /// @param n_seg Samples per segment (including shared endpoints once), >= 2.
    /// @throws std::invalid_argument when @p n_seg < 2.
    void set_diamond_path(int n_seg = 4);

    /// @brief \(\omega(\mathbf{q})\) for every point in `qfrac`.
    ///
    /// @param hessian_sc Cartesian force constants [eV/Å²], shape
    ///                   `[3 N_sc, 3 N_sc]`, \(N_\mathrm{sc}=N\cdot n_a n_b n_c\).
    /// @param unit       Unit-cell Frame (atomic numbers via `kAtom_atomic_number`,
    ///                   lattice via `box`; not mutated).
    /// @param na         Supercell repeats along \(\mathbf{a}\) (≥1).
    /// @param nb         Supercell repeats along \(\mathbf{b}\) (≥1).
    /// @param nc         Supercell repeats along \(\mathbf{c}\) (≥1).
    /// @param average_origins Average equivalent translated blocks before the Fourier sum.
    ///        Pass `PhononResult::acoustic_sum_rule` to preserve projected translations
    ///        at Γ. The default uses only the home-cell rows.
    /// @param with_modes Retain D(q) and its complex eigenvectors without a nonanalytic field correction.
    /// @return Owned spectrum; frequencies [cm⁻¹].
    /// @throws std::invalid_argument on shape / factor / atom-count mismatch.
    [[nodiscard]] PhononDispersionResult compute(const xt::xtensor<double, 2>& hessian_sc, const cpu::Frame& unit,
                                                 int na, int nb, int nc, bool average_origins = false,
                                                 bool with_modes = false) const;

    /// @brief Interpolate supplied periodic Cartesian force constants without running forces.
    /// @param unit Fully periodic basis cell [Å] with atomic numbers accepted by mass_amu().
    /// @param supercell Repeated geometry [Å] in expand_supercell order.
    /// @param hessian Full finite symmetric [3N,3N] matrix [eV/Å²], xyz per supercell atom.
    ///        Translated entries must agree within 1e-10 times max(1, |home entry|).
    /// @param na,nb,nc Positive diagonal repeats along the three lattice vectors.
    /// @return All 3n signed wavenumbers [cm⁻¹] at each requested point, including translations.
    /// @throws std::invalid_argument for incompatible dimensions, geometry or force constants.
    [[nodiscard]] PhononDispersionResult compute_from_cartesian(const cpu::Frame& unit, const cpu::Frame& supercell,
                                                                const xt::xtensor<double, 2>& hessian, int na, int nb,
                                                                int nc) const;

    /// @brief Raw Cartesian Fourier force constants C(q) [eV/Å²].
    ///
    /// Sums home-cell rows over all partner images with exp(+2πi q·R).
    /// Between supercell grid points, R is the signed lattice translation
    /// giving the shortest basis-pair separation. Tied images share the
    /// block equally. Interactions with more distant periodic copies
    /// cannot be resolved from a finite supercell. Increase its size
    /// until the interpolated bands converge.
    /// No mass weighting or Hermitian projection is applied to this matrix.
    /// @param hessian_sc Cartesian IFCs [eV/Å²], shape [3N_sc,3N_sc].
    /// @param unit Primitive unit-cell Frame (not mutated).
    /// @param na,nb,nc Supercell repeats in expand_supercell atom order.
    /// @param q_frac Fractional wavevector in the unit reciprocal basis.
    /// @param max_asymmetry Optional raw max |C−C†|/2 [eV/Å²].
    /// @return Raw complex [3N,3N] matrix at q.
    xt::xtensor<std::complex<double>, 2> force_constants_at_q(const xt::xtensor<double, 2>& hessian_sc,
                                                              const cpu::Frame& unit, int na, int nb, int nc,
                                                              const std::array<double, 3>& q_frac,
                                                              double* max_asymmetry = nullptr) const;

    /// @brief Frequencies [cm⁻¹] at a single fractional q (ascending).
    ///
    /// @param hessian_sc Cartesian Φ [eV/Å²], shape `[3 N_sc, 3 N_sc]`.
    /// @param unit       Unit-cell Frame.
    /// @param na,nb,nc   Supercell factors of `hessian_sc`.
    /// @param q_frac     Fractional wavevector.
    /// @return Length-\(3N\) wavenumbers [cm⁻¹], ascending.
    [[nodiscard]] std::vector<double> frequencies_at_q(const xt::xtensor<double, 2>& hessian_sc, const cpu::Frame& unit,
                                                       int na, int nb, int nc,
                                                       const std::array<double, 3>& q_frac) const;

    /// @brief Directional Γ limits with the macroscopic field of a 3D insulator.
    /// @param hessian_sc Analytic zero-field supercell IFCs [eV/Å²], finite symmetric [3N_sc,3N_sc].
    /// @param unit Original fully periodic unit cell [Å] with atomic numbers accepted by mass_amu().
    /// @param na,nb,nc Supercell factors in expand_supercell order.
    /// @param directions Nonempty list of finite nonzero Cartesian vectors, arbitrary scale.
    /// @param born_charges Neutral Born tensors [e] in unit atom order, indexed by polarization then displacement.
    /// @param dielectric Symmetric positive definite relative electronic permittivity (Cartesian).
    /// @param average_origins Pass PhononResult::acoustic_sum_rule to average equivalent origins.
    /// @return One ascending row of 3N signed wavenumbers [cm⁻¹] per direction, independent of qfrac.
    /// @throws std::invalid_argument for invalid cell, IFCs, directions or response tensors.
    [[nodiscard]] std::vector<std::vector<double>> gamma_frequencies_cm(
        const xt::xtensor<double, 2>& hessian_sc, const cpu::Frame& unit, int na, int nb, int nc,
        const std::vector<std::array<double, 3>>& directions,
        const std::vector<std::array<std::array<double, 3>, 3>>& born_charges,
        const std::array<std::array<double, 3>, 3>& dielectric, bool average_origins = false) const;

  private:
    std::vector<std::array<double, 3>> qfrac_;
};

} // namespace ATV::cpu::vib
