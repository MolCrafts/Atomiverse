/// @file cpu/gpw/berry_polarization.h
/// @brief Berry-phase (King–Smith–Vanderbilt) formal polarization (CPU GPW).
///
/// After multi-k SCF on strings of k-points along each reciprocal lattice
/// vector (AO-basis Bloch MOs from `GpwDft`), the electronic polarization is
/// the string-averaged Berry phase of the occupied manifold
/// \(\varphi_i = \operatorname{Im}\ln\prod_j \det M^{(j)}\) with
/// \(M^{(j)}=C^\dagger(k_j)\,S^{(k_j,k_{j+1})}\,C(k_{j+1})\) and phased AO
/// overlaps \(S\) that carry \(e^{-i\mathbf b\cdot\mathbf r}\)
/// (King-Smith & Vanderbilt, Phys. Rev. B 47, 1651 (1993); Resta,
/// Rev. Mod. Phys. 66, 899 (1994)). Closing links use the short reciprocal
/// step \(b = 2\pi/(L_i J)\) with wrapped k-labels (same convention as
/// multi-k MLWF).
/// The Cartesian Gaussian Fourier overlap is exact in every angular term:
/// \(\int a(\mathbf r)b(\mathbf r)e^{-i\mathbf q\cdot\mathbf r}d^3r\).
/// Here \(\mathbf q\) is the short unwrapped ket-minus-bra step [Bohr⁻¹]
/// and primitive coordinates are [Bohr]; the phase sign is negative.
///
/// **Closed shell** (`!is_uks()`): spin factor \(f=2\),
/// \(p^\mathrm{el}=f\varphi/2\pi\), quantum 2 for all-even valences, 1
/// otherwise.
/// **Collinear spin** (`is_uks()`): each spin channel has its own occupied
/// manifold; \(p^\mathrm{el}=(\varphi_\uparrow+\varphi_\downarrow)/2\pi\),
/// total wrapped with quantum 1. Metallic smearing is rejected (insulator
/// required).
///
/// Scope: closed-shell or collinear UKS insulator, orthorhombic cell (GPW
/// convention).
///
/// @code
///   // frame: Si positions [Å], Z in kAtom_atomic_number,
///   //        box = Box::orthorhombic(a/√2, a/√2, a) [Å] (BCT Si)
///   cpu::gpw::GpwDft dft{{{molrs::Element::Si,
///                          cpu::gpw::GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
///                          cpu::gpw::GthPotential(molrs::Element::Si, "GTH-PADE-q4")}},
///                        /*cutoff_ry=*/100.0, cpu::xc::XCType::PADE};
///   dft.build(frame);
///
///   cpu::gpw::BerryPolarization berry;   // set_strings, set_directions
///   auto r = berry.compute(dft, frame);
///   // r.p_frac[i]  — total formal polarization along a_i [e, fractional]
///   // r.dipole_e_ang — Cartesian cell dipole P·a  [e Å]
/// @endcode
#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/gpw/gpw.h"

namespace ATV::cpu::gpw
{

/// @brief Result of a Berry-phase polarization calculation on GPW.
///
/// Fractional components are along the orthorhombic lattice vectors
/// \(\mathbf a_i\), in units of the elementary charge \(e\). Closed-shell:
/// spin factor 2, `p_frac` wrapped into \((-1,1]\) (quantum 2) when every
/// ionic valence is even, else as for spin (quantum 1). Collinear
/// spin: factor 1 per channel, `p_frac` wrapped into \((-0.5,0.5]\)
/// (quantum 1). Only the ionic term is populated for unselected axes.
/// On a computed axis the integer branch is
/// \( (p^\mathrm{ion}+p^\mathrm{el}-p)/Q \).
struct BerryPolarizationResult
{
    /// String-averaged alpha phase [rad], zero for an empty channel.
    std::array<double, 3> phase_alpha{};
    /// Beta phase [rad], equal to alpha for closed shells and zero for an empty channel.
    std::array<double, 3> phase_beta{};
    /// Polarization quantum Q [e].
    double quantum = 0.0;
    /// String-averaged electronic Berry phase per direction [rad].
    /// Closed-shell: single-manifold \(\varphi\). Collinear: mean of the
    /// two spin phases \((\varphi_\uparrow+\varphi_\downarrow)/2\).
    std::array<double, 3> phase_el{};
    /// Electronic polarization [e, fractional]: \(2\varphi/2\pi\) closed-
    /// shell, \((\varphi_\uparrow+\varphi_\downarrow)/2\pi\) collinear.
    std::array<double, 3> p_el_frac{};
    /// Ionic polarization \(\sum_a Z^\mathrm{val}_a \tau_{a,i}\)
    /// (\(\tau\) wrapped into [0,1)) [e, fractional].
    std::array<double, 3> p_ion_frac{};
    /// Total formal polarization, wrapped into the quantum window [e, fractional].
    std::array<double, 3> p_frac{};
    /// Cartesian cell dipole \(\sum_i p_i\,a_i\,\hat e_i\) [e Å] for the
    /// orthorhombic cell (meaningful when all three directions are computed).
    std::array<double, 3> dipole_e_ang{};
    /// Which directions were computed (`BerryPolarization::set_directions`).
    std::array<bool, 3> computed{};
    /// Whether every SCF that fed a computed direction converged.
    bool scf_converged = false;
    /// Last SCF total energy [Hartree] (final direction computed).
    double energy_ha = 0.0;
};

/// @brief Discretized Berry-phase polarization on the GPW method
///        (string-mesh multi-k SCF + occupied overlap determinants).
///
/// For each requested lattice direction the method configures an explicit
/// string k-mesh (string-major layout; TR folding off), runs `GpwDft::calc_energy`,
/// and averages \(\operatorname{Im}\ln\det M\) over the \(N_\perp^2\)
/// strings. Occupied-only determinants make the phase gauge-invariant under
/// band mixing at interior string points.
class BerryPolarization
{
  public:
    /// @brief k points of the strings along each direction.
    /// @param k_perp Transverse mesh \(N_\perp\), >= 1: \(N_\perp^2\) strings. Default 2.
    /// @param k_string Points per string \(J\), >= 2. Default 4.
    /// @throws std::invalid_argument for a count outside its range.
    void set_strings(int k_perp, int k_string);
    /// @brief Transverse mesh per direction.
    [[nodiscard]] int k_perp() const { return k_perp_; }
    /// @brief k points per string.
    [[nodiscard]] int k_string() const { return k_string_; }

    /// @brief Lattice directions to compute (default: all three).
    /// @param directions One flag per lattice vector.
    /// @throws std::invalid_argument if no direction is selected.
    void set_directions(std::array<bool, 3> directions);
    /// @brief Lattice directions to compute.
    [[nodiscard]] const std::array<bool, 3>& directions() const { return directions_; }

    /// @brief Fractional k-points of all strings along direction `dir`.
    ///
    /// String-major layout: `k_perp*k_perp` blocks of `k_string`
    /// consecutive points; within a string the `dir` component is
    /// \(j/J\), transverse components \(i/N_\perp\); all in [0,1).
    ///
    /// @param dir Lattice direction in [0,2].
    /// @return `k_perp^2 * k_string` fractional (crystal) k-points.
    [[nodiscard]] std::vector<std::array<double, 3>> string_kpoints(int dir) const;

    /// @brief Multi-k SCF strings + Berry phase for the geometry in `frame`.
    ///
    /// For each requested direction: gives the method the string mesh
    /// (equal weights), runs `method.calc_energy(frame)`, then forms
    /// link determinants from `last_result()` occupied Bloch MOs. Identical
    /// meshes share one solve in the last selected direction’s order. The spin-independent
    /// AO link is shared by the occupied spin manifolds.
    ///
    /// @param method GPW DFT method (`build()` already done). It keeps the
    ///               k points of the last direction.
    /// @param frame  Geometry (positions [Å], Z, orthorhombic box [Å]); the
    ///               SCF energy [eV] is written to `frame.meta[kEnergy]`.
    /// @return Owned `BerryPolarizationResult` (fractional [e], dipole [e Å]).
    /// @throws std::invalid_argument on metallic smearing or a non-periodic
    ///         cell, a charged filling or an unresolved insulating gap.
    /// @throws std::runtime_error if a mesh fails to converge or lacks orbitals.
    /// @throws std::logic_error when `method` was not `build()`'d.
    [[nodiscard]] BerryPolarizationResult compute(GpwDft& method, Frame& frame) const;

  private:
    int k_perp_ = 2;
    int k_string_ = 4;
    std::array<bool, 3> directions_{true, true, true};
};

} // namespace ATV::cpu::gpw
