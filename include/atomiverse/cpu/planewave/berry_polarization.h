/// @file cpu/planewave/berry_polarization.h
/// @brief Berry-phase (King–Smith–Vanderbilt) formal polarization (CPU PW).
///
/// After a self-consistent density from `cpu::pw::PW`, occupied
/// Bloch states are diagonalized non-self-consistently on strings of
/// k-points along each reciprocal lattice vector and the electronic
/// polarization is the string-averaged Berry phase
/// \(\varphi_i = \operatorname{Im}\ln\prod_j \det S^{(j)}\)
/// (King-Smith & Vanderbilt, Phys. Rev. B 47, 1651 (1993); Resta,
/// Rev. Mod. Phys. 66, 899 (1994)).
///
/// **Closed shell**: spin factor \(f=2\),
/// \(p^\mathrm{el}=f\varphi/2\pi\), quantum 2 for all-even valences, 1 otherwise.
/// **Collinear spin** (`PW::set_spin`): each spin channel has
/// its own occupied manifold; \(p^\mathrm{el}=(\varphi_\uparrow+
/// \varphi_\downarrow)/2\pi\) (factor 1 per channel), total wrapped with
/// quantum 1. Metallic smearing is rejected (insulator required).
/// The `set_*` functions of `BerryPolarization` choose the strings.
///
/// @code
///   cpu::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("Si.upf")}, /*ecut_ry=*/15.0,
///                  cpu::xc::XCType::LSDA};
///   pw.set_k_points({{2, 2, 2}, /*gamma_centered=*/true});
///   // optional collinear: pw.set_spin(true);
///
///   cpu::pw::BerryPolarization berry;   // optional: berry.set_strings(3, 8);
///   auto r = berry.compute(pw, frame);
///   // r.p_frac[i]  — total formal polarization along a_i [e, fractional]
///   // r.dipole_e_ang — Cartesian cell dipole P*V [e Å]
/// @endcode
#pragma once

#include <array>
#include <vector>

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw.h"

namespace ATV::cpu::pw
{

/// @brief Result of a Berry-phase polarization calculation.
///
/// Fractional components are along the lattice vectors \(\mathbf a_i\), in
/// units of the elementary charge \(e\). Closed-shell with even ionic valences:
/// `p_frac` wrapped into \((-1,1]\) (quantum 2). Odd valences or collinear spin:
/// `p_frac` wrapped into \((-0.5,0.5]\) (quantum 1).
struct BerryPolarizationResult
{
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
    /// Total formal polarization, centered modulo the quantum [e].
    std::array<double, 3> p_frac{};
    /// Cartesian cell dipole \(\sum_i p_i\,\mathbf a_i\) [e Å]; sums the
    /// computed directions only (meaningful when all three are computed).
    std::array<double, 3> dipole_e_ang{};
    /// Which directions were computed (mirrors
    /// `BerryPolarization::directions`).
    std::array<bool, 3> computed{};
    bool scf_converged = false; ///< Whether the preceding SCF converged.
    /// SCF total energy including D2 or D3 [Ry].
    double energy_ry = 0;
};

/// @brief Discretized Berry-phase polarization on the PW method
///        (NSCF strings on the frozen SCF \(V_\mathrm{eff}\)).
///
/// Occupied-only determinants make the phase gauge-invariant under any
/// band mixing at interior string points; the closing link
/// \(k_{J-1}\to k_0+\mathbf b_i\) uses the periodic-gauge coefficient
/// shift \(c_{n,k_0+\mathbf b}(\mathbf G)=c_{n,k_0}(\mathbf G+\mathbf b)\).
class BerryPolarization
{
  public:
    /// @brief k-points of the strings along each direction.
    /// @param k_perp Transverse mesh \(N_\perp\), >= 1: \(N_\perp^2\) strings. Default 2.
    /// @param k_string Points per string \(J\), >= 2. Default 4.
    /// @throws std::invalid_argument for a count outside its range.
    void set_strings(int k_perp, int k_string);
    /// @brief Transverse mesh per direction.
    [[nodiscard]] int k_perp() const { return k_perp_; }
    /// @brief k-points per string.
    [[nodiscard]] int k_string() const { return k_string_; }

    /// @brief Lattice directions to compute (default: all three).
    /// @param directions One flag per lattice vector.
    void set_directions(std::array<bool, 3> directions) { directions_ = directions; }
    /// @brief Lattice directions to compute.
    [[nodiscard]] std::array<bool, 3> directions() const { return directions_; }

    /// @brief Fractional k-points of all strings along direction `dir`.
    ///
    /// String-major layout: `k_perp*k_perp` blocks of `k_string`
    /// consecutive points; within a string the `dir` component is
    /// \(j/J\), transverse components \(i/N_\perp\); all in [0,1).
    ///
    /// @param dir Lattice direction in [0,2].
    /// @return `k_perp^2 * k_string` fractional (crystal) k-points.
    [[nodiscard]] std::vector<std::array<double, 3>> string_kpoints(int dir) const;

    /// @brief SCF + Berry-phase strings for a fixed-occupation insulator.
    /// Requires a resolved indirect gap across the selected strings and spins.
    /// Omitted directions retain only the ionic sum.
    /// @param method Plane-wave method, not changed.
    /// @param frame  Atom positions [Å], types (Z), simulation cell.
    /// @return Owned `BerryPolarizationResult` (fractional [e], dipole [e Å]).
    [[nodiscard]] BerryPolarizationResult compute(const PW& method, const cpu::Frame& frame) const;

  private:
    int k_perp_ = 2;
    int k_string_ = 4;
    std::array<bool, 3> directions_{true, true, true};
};

} // namespace ATV::cpu::pw
