/// @file cpu/dynamics/fix_addforce.h
/// @brief CPU constant external force on the atoms of one type.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/internal/force_argument_revision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/bias.h"

namespace ATV::cpu::md
{

/// @brief Add a constant force to atoms of one type (metal units).
///
/// For every selected atom:
///
///   \[
///     \mathbf{F}_i \mathrel{+}= \mathbf{F}^{\mathrm{add}},\qquad
///     U \mathrel{+}= -\mathbf{F}^{\mathrm{add}}\cdot\mathbf{r}_i^{\mathrm{u}}
///   \]
///
/// with \(\mathbf{F}^{\mathrm{add}}\) in eV/Å, \(\mathbf{F}\) in eV/Å,
/// \(U\) in eV. Unwrapped coordinates use orthorhombic image flags
/// (\(\mathbf{r}^{\mathrm{u}} = \mathbf{r} + \mathrm{image}\cdot\mathbf{L}\));
/// triclinic unwrap is not supported in this foothold (throws if non-ortho).
///
/// Bound by default at `md::Phase::post_force` so pair / bonded / kspace forces
/// accumulate first. For single-point Evaluate, register explicitly:
/// `eval.on(evaluate::Phase::evaluate).add(FixAddForce{Fx,Fy,Fz,type})`.
///
/// ── Not in scope (see spec `constant-force-pull-ion`) ──────────────── forces
/// that vary in space or time, region selection, a user-defined energy, the
/// RESPA level, a pulling spring, and a virial tally for the added force.
class FixAddForce : public cpu::Bias
{
  public:
    /// @param Fx Force x-component [eV/Å] (metal units).
    /// @param Fy Force y-component [eV/Å].
    /// @param Fz Force z-component [eV/Å].
    /// @param type_id Atom type to accelerate (matches `kAtom_type`).
    FixAddForce(double Fx, double Fy, double Fz, int type_id) : type_id_(type_id) { set_force(Fx, Fy, Fz); }

    /// @brief Replace the added force.
    /// @param Fx Component along x [eV/Å].
    /// @param Fy Component along y [eV/Å].
    /// @param Fz Component along z [eV/Å].
    void set_force(double Fx, double Fy, double Fz)
    {
        if (!std::isfinite(Fx) || !std::isfinite(Fy) || !std::isfinite(Fz))
            throw std::invalid_argument("FixAddForce: force Fx, Fy, Fz must be finite [eV/Å]");
        Fx_ = Fx;
        Fy_ = Fy;
        Fz_ = Fz;
    }
    /// @return Force component along x [eV/Å].
    [[nodiscard]] double Fx() const noexcept { return Fx_; }
    /// @return Force component along y [eV/Å].
    [[nodiscard]] double Fy() const noexcept { return Fy_; }
    /// @return Force component along z [eV/Å].
    [[nodiscard]] double Fz() const noexcept { return Fz_; }
    /// @return Selected atom type.
    [[nodiscard]] int type_id() const noexcept { return type_id_; }

    std::string name() const override { return "fix_addforce"; }

    std::vector<DefaultBinding> default_bindings() const override
    {
        // After physical forces; before final velocity half-kick.
        return {ATV::make_binding(ATV::md::Phase::post_force, +100)};
    }

    /// @brief Invalidate the initial Verlet force after a parameter edit.
    /// @return Revision of the current constant bias arguments.
    std::uint64_t force_revision() const override { return revision_.observe(Fx_, Fy_, Fz_, type_id_); }

    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

    /// @return Last bias energy contribution written this launch [eV].
    double last_energy() const noexcept { return last_u_; }

  private:
    double Fx_ = 0.0, Fy_ = 0.0, Fz_ = 0.0;
    int type_id_;
    mutable ATV::internal::ForceArgumentRevision revision_;
    double last_u_ = 0.0;
};

} // namespace ATV::cpu::md
