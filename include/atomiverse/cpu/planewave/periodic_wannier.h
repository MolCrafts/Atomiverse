/// @file cpu/planewave/periodic_wannier.h
/// @brief Periodic multi-k maximally localized Wannier functions (CPU PW).
///
/// Marzari–Vanderbilt construction on the occupied manifold of a plane-wave
/// SCF (Marzari & Vanderbilt, Phys. Rev. B 56, 12847 (1997); Marzari et al.,
/// Rev. Mod. Phys. 84, 1419 (2012)). After SCF, Bloch states are recomputed
/// non-self-consistently on the frozen \(V_\mathrm{eff}\) at every
/// Monkhorst–Pack k-point; neighbor overlap matrices
/// \(M^{(\mathbf k,\mathbf b)}\) feed a projection initialization
/// (bond-centered Gaussians for elemental semiconductors) and an optional
/// conjugate-gradient minimization of the spread. Centers come from the Berry-phase formula
/// \(\mathbf r_n = -N_k^{-1}\sum_{\mathbf k,\mathbf b} w_b\,\mathbf b\,
/// \operatorname{Im}\ln M_{nn}\).
///
/// **Collinear spin:** with `PW::set_spin`, α and β occupied
/// manifolds are localized independently on frozen
/// \(V_{\mathrm{eff},\sigma}\) (fixed occupations; insulator only). Centers
/// are concatenated α then β; see `PeriodicWannierResult::spin`.
///
/// The `set_*` functions of `PeriodicWannier` tune the localization. No
/// metallic smearing / disentanglement in this product path.
///
/// @code
///   cpu::pw::PW pw{{std::make_shared<cpu::pw::UpfPseudopotential>("Si.upf")}, /*ecut_ry=*/15.0,
///                  cpu::xc::XCType::LSDA};
///   pw.set_k_points({{2, 2, 2}, /*gamma_centered=*/true});
///   pw.set_spin(true);             // M = 0 closed-shell collinear
///
///   cpu::pw::PeriodicWannier mlwf;   // optional: mlwf.set_k_points({{4, 4, 4}, true, false}), …
///   auto r = mlwf.compute(pw, frame);
///   // r.centers[i] [Å], r.spreads[i] [Å²], r.n_wann_up / r.n_wann_dn
/// @endcode
#pragma once

#include <array>
#include <optional>
#include <vector>

#include "atomiverse/cpu/electronic/wannier_localization.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/planewave/pw.h"
#include "atomiverse/electronic/k_points.h"

namespace ATV::cpu::pw
{

/// @brief Result of a periodic multi-k MLWF calculation.
struct PeriodicWannierResult
{
    /// Wannier centroids \(\langle\mathbf r\rangle_n\) [Å].
    /// Collinear spin: α manifold first, then β.
    std::vector<std::array<double, 3>> centers;
    /// Orbital spreads \(\Omega_n=\langle r^2\rangle_n-|\langle\mathbf r\rangle_n|^2\)
    /// [Å²] (SMV discretization).
    std::vector<double> spreads;
    /// Spin index per center: 0 = ↑, 1 = ↓. Empty when restricted.
    std::vector<int> spin;
    /// \(\sum_n\Omega_n\) after localization [Å²] (all channels).
    double total_spread = 0.0;
    /// Gauge-invariant spread summed over spin channels [Å²].
    double invariant_spread = 0.0;
    /// \(\sum_n\Omega_n\) of the unrotated (identity-gauge) manifold [Å²].
    double total_spread_initial = 0.0;
    /// Density SCF iterations before the frozen-potential solve.
    int scf_iterations = 0;
    /// Line searches done (max over spin channels).
    int iterations = 0;
    /// Whether every spin channel stopped with
    /// \(\|\mathrm{G}\|_\infty < \texttt{tol}\) (or max_iter == 0).
    bool converged = false;
    /// Whether the preceding SCF converged.
    bool scf_converged = false;
    /// SCF total energy including D2 or D3 [Ry].
    double energy_ry = 0.0;
    /// Number of Wannier functions (restricted: occupied bands;
    /// spin: \(n_\uparrow+n_\downarrow\)).
    int n_wann = 0;
    /// Occupied α count when collinear; 0 when restricted.
    int n_wann_up = 0;
    /// Occupied β count when collinear; 0 when restricted.
    int n_wann_dn = 0;
};

/// @brief Multi-k Marzari–Vanderbilt MLWF on the PW method.
///
/// Occupied-only manifold; projection initialization onto `n_wann` real-space
/// Gaussians at caller-supplied or auto diamond bond midpoints when the frame
/// has two identical atoms on the diamond basis. Collinear spin localizes each
/// channel separately (see `PeriodicWannierResult`).
class PeriodicWannier
{
  public:
    /// @brief k points of the localization, independent of the SCF mesh.
    /// @param mesh Mesh with at least one point on every axis. The
    ///        localization needs every point, so `time_reversal` must be
    ///        false. Default 2×2×2 with Γ.
    /// @throws std::invalid_argument for any other mesh.
    void set_k_points(const ATV::electronic::MonkhorstPack& mesh);
    /// @brief Mesh of the localization.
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
    ///        orbitals (default, α = 1 Å⁻² at the diamond bond midpoints), or
    ///        the bands as they come (`std::nullopt`).
    /// @param projection Trial orbitals, the same for both spin channels.
    /// @throws std::invalid_argument when `alpha_ang` is not finite and > 0.
    void set_projection(std::optional<electronic::GaussianProjection> projection);
    /// @brief Trial orbitals of the first gauge; empty for the band gauge.
    [[nodiscard]] const std::optional<electronic::GaussianProjection>& projection() const { return projection_; }

    /// @brief SCF + multi-k MLWF for the geometry in `frame`.
    /// @param method Plane-wave method, not changed.
    /// @param frame  Atom positions [Å], types (Z), simulation cell.
    /// @return Owned `PeriodicWannierResult` (centers [Å], spreads [Å²]).
    /// @throws std::invalid_argument on a metallic method, an empty
    ///         occupied manifold, trial centers that do not match it, or an
    ///         incompatible spin multiplicity.
    [[nodiscard]] PeriodicWannierResult compute(const PW& method, const cpu::Frame& frame) const;

  private:
    ATV::electronic::MonkhorstPack k_points_{{2, 2, 2}, /*gamma_centered=*/true, /*time_reversal=*/false};
    int max_iter_ = 200;
    double tol_ = 1e-8;
    double step_ = 0.5;
    std::optional<electronic::GaussianProjection> projection_{std::in_place};
};

/// @brief Four tetrahedral Si–Si bond midpoints of the diamond 2-atom cell
///        with atoms at \(\mathbf 0\) and \((a/4)(1,1,1)\) [Å].
///
/// Midpoints: \((a/8)(\pm1,\pm1,\pm1)\) with an even number of minus signs.
///
/// @param a_ang Cubic lattice constant [Å] (must be > 0).
/// @return Four Cartesian centers [Å].
/// @throws std::invalid_argument when `a_ang <= 0`.
std::array<std::array<double, 3>, 4> diamond_bond_midpoints(double a_ang);

} // namespace ATV::cpu::pw
