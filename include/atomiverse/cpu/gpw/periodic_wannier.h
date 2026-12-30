/// @file cpu/gpw/periodic_wannier.h
/// @brief Periodic multi-k maximally localized Wannier functions (CPU GPW).
///
/// Marzari–Vanderbilt construction on the occupied manifold of a GPW SCF
/// (Marzari & Vanderbilt, Phys. Rev. B 56, 12847 (1997); Marzari et al.,
/// Rev. Mod. Phys. 84, 1419 (2012)). After multi-k SCF, neighbor AO overlaps
/// \(M^{(\mathbf k,\mathbf b)}\) feed a projection initialization
/// (bond-centered Gaussians for elemental semiconductors) and an optional
/// conjugate-gradient minimization of the spread. Centers come from the Berry-phase formula
/// \(\mathbf r_n = -N_k^{-1}\sum_{\mathbf k,\mathbf b} w_b\,\mathbf b\,
/// \operatorname{Im}\ln M_{nn}\).
/// Neighbor AO matrices use exact Cartesian Gaussian Fourier overlaps
/// \(\int a(\mathbf r)b(\mathbf r)e^{-i\mathbf q\cdot\mathbf r}d^3r\),
/// retaining every angular term. The short unwrapped ket-minus-bra step
/// \(\mathbf q\) is [Bohr⁻¹] with primitive positions [Bohr]; the exponent
/// has a negative sign. Neighbor vectors used for centers/weights are [Å⁻¹]
/// and are converted to [Bohr⁻¹] for this integral.
///
/// **Collinear spin:** after `GpwDft::set_spin`, α and β
/// occupied manifolds are localized independently from the occupied columns
/// of `C_k` and `C_k_beta` (fixed occupations; insulator only). Centers are
/// concatenated α then β; see `PeriodicWannierResult::spin`. The geometry's
/// spin-independent AO Fourier operators are built once per compute call
/// and borrowed by both channel contractions.
///
/// Scope: closed-shell insulator or collinear UKS insulator, orthorhombic
/// cell, no metallic smearing / disentanglement.
///
/// @code
///   // frame: Si positions [Å], Z in kAtom_atomic_number,
///   //        box = Box::orthorhombic(a/√2, a/√2, a) [Å] (BCT Si)
///   cpu::gpw::GpwDft dft{{{molrs::Element::Si,
///                          cpu::gpw::GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
///                          cpu::gpw::GthPotential(molrs::Element::Si, "GTH-PADE-q4")}},
///                        /*cutoff_ry=*/100.0, cpu::xc::XCType::PADE};
///   dft.set_spin(8, 8);   // collinear UKS (M = 0): 8↑ + 8↓
///   dft.build(frame);
///
///   cpu::gpw::PeriodicWannier mlwf;   // set_k_points, set_projection, …
///   auto r = mlwf.compute(dft, frame);
///   // r.centers[i] [Å], r.spreads[i] [Å²], r.n_wann_up / r.n_wann_dn
/// @endcode
#pragma once

#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "atomiverse/cpu/electronic/wannier_localization.h"
#include "atomiverse/cpu/gpw/gpw.h"

namespace ATV::cpu::gpw
{

/// @brief Result of a periodic multi-k MLWF calculation on GPW.
struct PeriodicWannierResult
{
    /// Wannier centroids \(\langle\mathbf r\rangle_n\) [Å].
    /// Collinear spin: α manifold first, then β.
    std::vector<std::array<double, 3>> centers;
    /// Orbital spreads \(\Omega_n=\langle r^2\rangle_n-|\langle\mathbf r\rangle_n|^2\)
    /// [Å²] (SMV discretization).
    std::vector<double> spreads;
    /// Spin index per center: 0 = ↑, 1 = ↓. Empty when restricted (RKS).
    std::vector<int> spin;
    /// \(\sum_n\Omega_n\) after localization [Å²] (all channels).
    double total_spread = 0.0;
    /// \(\sum_n\Omega_n\) of the unrotated (identity-gauge) manifold [Å²].
    double total_spread_initial = 0.0;
    /// Line searches done (max over spin channels).
    int iterations = 0;
    /// Whether every spin channel stopped with
    /// \(\|\mathrm{G}\|_\infty < \texttt{tol}\) (or `max_iter == 0`).
    bool converged = false;
    /// Whether the preceding SCF converged.
    bool scf_converged = false;
    /// SCF total energy [Hartree].
    double energy_ha = 0.0;
    /// Number of Wannier functions (RKS: occupied bands; UKS:
    /// \(n_\alpha+n_\beta\)).
    int n_wann = 0;
    /// Occupied α count when collinear UKS; 0 when restricted (RKS).
    int n_wann_up = 0;
    /// Occupied β count when collinear UKS; 0 when restricted (RKS).
    int n_wann_dn = 0;
};

/// @brief Multi-k Marzari–Vanderbilt MLWF on the GPW method (AO basis).
///
/// Occupied-only manifold; projection initialization onto `n_wann` real-space
/// Gaussians at caller-supplied or auto BCT diamond bond midpoints when the
/// system is 4 identical Si-like atoms with 8 occupied orbitals **per channel**.
/// Collinear UKS localizes each spin channel separately (see
/// `PeriodicWannierResult`).
class PeriodicWannier
{
  public:
    /// @brief k points of the SCF and the localization.
    /// @param mesh Mesh given to the method by `compute`, with at least two
    ///        points on every axis: a single point has no neighbor. The
    ///        localization needs every point, so `time_reversal` must be
    ///        false. Default 2×2×2.
    /// @throws std::invalid_argument for any other mesh.
    void set_k_points(const ATV::electronic::MonkhorstPack& mesh);
    /// @brief Mesh of the SCF and the localization.
    [[nodiscard]] const ATV::electronic::MonkhorstPack& k_points() const { return k_points_; }

    /// @brief Stop when \(\max_{k,mn}|G_{mn}(k)|\) falls below @p tol.
    /// @param tol Largest gradient element [Å²], > 0. Default 1e-8.
    /// @throws std::invalid_argument when @p tol is not finite and > 0.
    void set_convergence(double tol);
    /// @brief Limit of the largest gradient element [Å²].
    [[nodiscard]] double tol() const { return tol_; }

    /// @brief Cap on the line searches.
    /// @param max_iter >= 0; 0 evaluates the first gauge. Default 200.
    /// @throws std::invalid_argument when @p max_iter < 0.
    void set_max_iter(int max_iter);
    /// @brief Maximum line searches.
    [[nodiscard]] int max_iter() const { return max_iter_; }

    /// @brief First trial step; later steps follow from the slope.
    /// @param step In units of \(1/(4\sum_b w_b)\) (dimensionless), > 0. Default 0.5.
    /// @throws std::invalid_argument when @p step is not finite and > 0.
    void set_step(double step);
    /// @brief First trial step in units of \(1/(4\sum_b w_b)\).
    [[nodiscard]] double step() const { return step_; }

    /// @brief First gauge \(U(\mathbf k)\): projection onto Gaussian trial
    ///        orbitals (default, α = 1 Å⁻²), or the bands as they come
    ///        (`std::nullopt`).
    /// @param projection Trial orbitals, the same for both spin channels.
    ///        Without centers they sit at the bond midpoints of the four-atom
    ///        diamond cell; any other system needs one center per Wannier
    ///        function of a channel.
    /// @throws std::invalid_argument when `alpha_ang` is not finite and > 0.
    void set_projection(std::optional<electronic::GaussianProjection> projection);
    /// @brief Trial orbitals of the first gauge; empty for the band gauge.
    [[nodiscard]] const std::optional<electronic::GaussianProjection>& projection() const { return projection_; }

    /// @brief Multi-k SCF + MLWF for the geometry in `frame`.
    ///
    /// Gives the method the mesh, runs `method.calc_energy(frame)`, then
    /// localizes the occupied Bloch manifold from `last_result()` (RKS: one channel; UKS: α then β).
    ///
    /// @param method GPW DFT method (`build()` already done). It keeps the
    ///               mesh.
    /// @param frame  Geometry (positions [Å], Z, orthorhombic box [Å]); the
    ///               SCF energy [eV] is written to `frame.meta[kEnergy]`.
    /// @return Owned `PeriodicWannierResult` (centers [Å], spreads [Å²]).
    /// @throws std::invalid_argument on metallic smearing, a non-periodic
    ///         cell, an indirect gap no larger than the larger SCF threshold
    ///         [Ha], missing empty bands or invalid trial centers.
    /// @throws std::runtime_error for an unconverged or incomplete SCF.
    /// @throws std::logic_error when `method` was not `build()`'d.
    [[nodiscard]] PeriodicWannierResult compute(GpwDft& method, Frame& frame) const;

  private:
    ATV::electronic::MonkhorstPack k_points_{{2, 2, 2}, /*gamma_centered=*/false, /*time_reversal=*/false};
    int max_iter_ = 200;
    double tol_ = 1e-8;
    double step_ = 0.5;
    std::optional<electronic::GaussianProjection> projection_{std::in_place};
};

/// @brief Eight Si–Si bond midpoints of the diamond BCT 4-atom orthorhombic
///        cell with edges \((a/\sqrt2,\,a/\sqrt2,\,a)\) [Å].
///
/// Atoms at fractional \((0,0,0)\), \((½,½,½)\), \((½,0,¼)\), \((0,½,¾)\).
/// Each of the four sites has four tetrahedral neighbors at distance
/// \(a\sqrt3/4\); the eight unique bonds yield eight midpoints (one MLWF each).
///
/// @param a_ang Cubic lattice constant [Å] (must be > 0).
/// @return Eight Cartesian centers [Å] inside/near the BCT cell.
/// @throws std::invalid_argument when `a_ang <= 0`.
std::array<std::array<double, 3>, 8> diamond_bct_bond_midpoints(double a_ang);

} // namespace ATV::cpu::gpw
