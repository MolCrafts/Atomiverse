/// @file cpu/dynamics/fix_wall_lj1043.h
/// @brief CPU Steele 10-4-3 continuum wall.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{

/// @brief Planar Steele 10-4-3 wall potential (metal units).
///
/// Integrated LJ continuum wall (Steele, *Surf. Sci.* **36**, 317 (1973)).
///
/// \[
/// V(r)=2\pi\varepsilon\left[
///   \tfrac{2}{5}(\sigma/r)^{10}-(\sigma/r)^{4}
///   -\frac{\sqrt{2}\,\sigma^{3}}{3\bigl(r+(0.61/\sqrt{2})\sigma\bigr)^{3}}
/// \right]
/// \]
///
/// with \(r\) the perpendicular distance from the wall plane to the atom on
/// the fluid side. For \(0<r\le r_c\), \(U(r)=V(r)-V(r_c)\). At the cutoff
/// the energy vanishes and the unshifted force remains. Both vanish beyond it.
/// Force is \(-\nabla U\) along the wall normal, positive away from the wall.
///
/// Bound by default at `md::Phase::post_force`. For single-point Evaluate,
/// register explicitly:
/// `eval.on(evaluate::Phase::evaluate).add(FixWallLJ1043{…})`.
///
/// The potential is defined only for \(r>0\): it diverges as
/// \(r\to0^+\), and its third term has a pole at \(r=-(0.61/\sqrt2)\sigma\),
/// so for \(-0.431\sigma < r < 0\) the expression is finite and *attractive*.
/// `launch` therefore throws `std::runtime_error` naming the axis, the wall
/// position and the offending coordinate when any owned atom reaches \(r\le0\),
/// before any of that launch's energy is written to the Frame.
///
/// Skipping such atoms silently would hide a broken configuration.
///
/// ── Not in scope ─────────────────────────────────────────────────────
/// variable wall position, multi-wall in one object, `units lattice`,
/// `fld yes`.
class FixWallLJ1043 : public cpu::Bias
{
  public:
    /// @param axis Wall normal: 0 = \(x\), 1 = \(y\), 2 = \(z\).
    /// @param side Fluid side: \(-1\) = lo (atoms with coord > wall_pos),
    ///             \(+1\) = hi (atoms with coord < wall_pos).
    /// @param wall_pos Wall plane coordinate [Å].
    /// @param epsilon Well depth \(\varepsilon\) [eV] (must be > 0).
    /// @param sigma Length \(\sigma\) [Å] (must be > 0).
    /// @param cutoff Interaction cutoff \(r_c\) [Å] (must be > 0).
    FixWallLJ1043(int axis, int side, double wall_pos, double epsilon, double sigma, double cutoff);

    [[nodiscard]] int axis() const noexcept { return axis_; }            ///< Normal: 0 = x, 1 = y, 2 = z.
    [[nodiscard]] int side() const noexcept { return side_; }            ///< -1 = lo, +1 = hi.
    [[nodiscard]] double wall_pos() const noexcept { return wall_pos_; } ///< Plane coordinate [Å].
    [[nodiscard]] double epsilon() const noexcept { return epsilon_; }   ///< Well depth [eV].
    [[nodiscard]] double sigma() const noexcept { return sigma_; }       ///< Length [Å].
    [[nodiscard]] double cutoff() const noexcept { return cutoff_; }     ///< Interaction cutoff [Å].

    [[nodiscard]] std::string name() const override { return "fix_wall_lj1043"; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        // After pair / bonded / kspace; before final velocity half-kick.
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

    /// @return Last wall energy contribution written this launch [eV].
    [[nodiscard]] double last_energy() const noexcept { return last_u_; }

  private:
    int axis_;
    int side_;
    double wall_pos_;
    double epsilon_;
    double sigma_;
    double cutoff_;
    double last_u_ = 0.0;
};

} // namespace ATV::cpu::md
