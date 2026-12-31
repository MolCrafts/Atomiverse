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

/// @brief Add a constant force to atoms of one type.
///
/// For every selected atom:
///
///   \[
///     \mathbf{F}_i \mathrel{+}= \mathbf{F}^{\mathrm{add}},\qquad
///     U \mathrel{+}= -\mathbf{F}^{\mathrm{add}}\cdot\mathbf{r}_i^{\mathrm{u}}
///   \]
///
/// Positions are unwrapped with the current cell \(H\) and signed images \(n_i\):
/// \(\mathbf r_i^{\mathrm u}=\mathbf r_i+Hn_i\). At fixed load, work delivered is
/// \(U(0)-U(t)\). The optional extensive virial adds the upper entries of
/// \(\sum_i \mathbf F^{\mathrm{add}}\otimes\mathbf r_i^{\mathrm u}\)
/// in xx, yy, zz, xy, xz, yz order. Energy and virial use run energy units.
///
/// Bound by default at `md::Phase::post_force` so pair / bonded / kspace forces
/// accumulate first. For single-point Evaluate, register explicitly:
/// `eval.on(evaluate::Phase::evaluate).add(FixAddForce{Fx,Fy,Fz,type})`.
///
/// Not supported: forces that vary in space or time, region selection, a user-defined energy or
/// a pulling spring.
class FixAddForce : public cpu::Bias
{
  public:
    /// @brief Apply a uniform load to one atom type.
    /// @param Fx Force x-component [run force].
    /// @param Fy Force y-component [run force].
    /// @param Fz Force z-component [run force].
    /// @param type_id Atom type to accelerate (matches `kAtom_type`).
    /// @param virial Include the load in requested stress tallies.
    FixAddForce(double Fx, double Fy, double Fz, int type_id, bool virial = false) : type_id_(type_id), virial_(virial)
    {
        set_force(Fx, Fy, Fz);
    }

    /// @brief Replace the added force.
    /// @param Fx Component along x [run force].
    /// @param Fy Component along y [run force].
    /// @param Fz Component along z [run force].
    void set_force(double Fx, double Fy, double Fz)
    {
        if (!std::isfinite(Fx) || !std::isfinite(Fy) || !std::isfinite(Fz))
            throw std::invalid_argument("FixAddForce: force Fx, Fy, Fz must be finite");
        Fx_ = Fx;
        Fy_ = Fy;
        Fz_ = Fz;
    }
    /// @return Force component along x [run force].
    [[nodiscard]] double Fx() const noexcept { return Fx_; }
    /// @return Force component along y [run force].
    [[nodiscard]] double Fy() const noexcept { return Fy_; }
    /// @return Force component along z [run force].
    [[nodiscard]] double Fz() const noexcept { return Fz_; }
    /// @return Selected atom type.
    [[nodiscard]] int type_id() const noexcept { return type_id_; }

    /// @brief Report whether the load contributes to stress.
    /// @return True when the external virial is enabled.
    [[nodiscard]] bool virial() const noexcept { return virial_; }

    std::string name() const override { return "fix_addforce"; }
    /// @brief Select this bias's rRESPA level (outermost by default).
    /// @return The force kind used by the integration schedule.
    [[nodiscard]] std::optional<ATV::md::RespaTerm> respa_term() const override { return ATV::md::RespaTerm::addforce; }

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

    /// @return Last bias energy contribution written this launch [run energy].
    double last_energy() const noexcept { return last_u_; }

  private:
    double Fx_ = 0.0, Fy_ = 0.0, Fz_ = 0.0;
    int type_id_;
    bool virial_;
    mutable ATV::internal::ForceArgumentRevision revision_;
    double last_u_ = 0.0;
};

} // namespace ATV::cpu::md
