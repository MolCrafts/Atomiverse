/// @file cpu/dynamics/piston_electrode.h
/// @brief Rigid electrode piston for constant normal pressure \(P_z\) (E6).
///
/// Treats one electrode type as a rigid body free only along
/// \(z\), with external force \(\pm P_{\mathrm{target}} A\). Component on
/// `cpu::md::MD` — not a Driver category, not inside `KSpace*`.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/precision.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/component.h"

namespace ATV::cpu::md
{

/// @brief Rigid \(z\)-piston electrode at target pressure \(P_z\).
///
/// Constant \(P_z\) by treating electrodes as **rigid pistons** (Marin-Laflèche
/// et al., JOSS 2020, 10.21105/joss.02373); a rigid piston is not a generic
/// barostat.
///
/// The electrode is one atom type and moves as one body: mass-weighted \(F_z\)
/// and equal \(v_z\), plus the external force \(\pm P_{\mathrm{target}} A\)
/// with the sign of `Side`. \(F_x=F_y=0\) and the \(xy\) offsets are restored.
/// The component does **not** solve for the electrode charges.
///
/// Instantaneous diagnostic pressure (positive when fluid compresses the wall
/// against the external load):
///
/// - `Side::Upper`: \(P_z = F_z^{\mathrm{atoms}} / A\)
/// - `Side::Lower`: \(P_z = -F_z^{\mathrm{atoms}} / A\)
///
/// with \(A = L_x L_y\). Equilibrium: \(\langle P_z\rangle \to P_{\mathrm{target}}\).
///
/// **Do not** register `FixFreeze` on the same type — this component owns the
/// piston dynamics for that type. Freeze the *other* wall separately.
///
/// @code
/// // units real: 1 atm on the upper plate.
/// cpu::md::PistonElectrode piston(/*type=*/3, /*P [style pressure]=*/1.0,
///                                 cpu::md::PistonElectrode::Side::Upper);
/// piston.set_damping(50.0); // optional COM friction [style time]
/// sim.set_observer(std::move(piston));
/// @endcode
class PistonElectrode : public cpu::Component
{
  public:
    /// @brief Time is reported under Modify.
    /// @return `ProfileCategory::modify`.
    ProfileCategory profile_category() const override { return ProfileCategory::modify; }
    /// @brief Which plate: sets the sign of \(F_{\mathrm{ext}} = \pm P A\).
    enum class Side
    {
        /// Wall below the fluid; external force \(+P A\) (pushes \(+z\)).
        Lower = 0,
        /// Wall above the fluid; external force \(-P A\) (pushes \(-z\)).
        Upper = 1,
    };

    /// @param type_id Atom type of this electrode piston (matches `kAtom_type`).
    /// @param P_target Target normal pressure [style pressure]. The run's
    /// pressure unit (metal: bar, real: atm).
    /// @param side Upper or lower wall (external-force sign).
    PistonElectrode(int type_id, double P_target, Side side);

    /// @return Frozen/piston atom type id.
    int type_id() const noexcept { return type_id_; }
    /// @return Wall side (external-force convention).
    Side side() const noexcept { return side_; }

    /// @brief Replace the target pressure.
    /// @param P_target Target \(P_z\) [style pressure].
    void set_P_target(double P_target);
    /// @return Target \(P_z\) [style pressure].
    [[nodiscard]] double P_target() const noexcept { return P_target_; }

    /// @brief Damp the motion of the centre of mass by
    ///        \(F_{\mathrm{damp}} = -M v_{\mathrm{com},z}/\tau\), an aid for
    ///        the equilibration. Off by default.
    /// @param tau_damp Time constant \(\tau\) > 0 [style time], or nothing
    ///        for no damping.
    void set_damping(std::optional<double> tau_damp);
    /// @return Damping time constant [style time], if any.
    [[nodiscard]] std::optional<double> tau_damp() const noexcept { return tau_damp_; }

    std::string name() const override { return "piston_electrode"; }

    std::vector<DefaultBinding> default_bindings() const override
    {
        // After physical forces / biases; before FixFreeze (+1000) so freeze
        // on a *different* type still works. Own type must not be frozen.
        return {ATV::make_binding(ATV::md::Phase::post_force, +900),
                ATV::make_binding(ATV::md::Phase::post_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, +200)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void initialize_forces(const LaunchContext& ctx) override { launch(ctx); }
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Instantaneous piston \(P_z\) [style pressure] from last `post_force`.
    double last_P_z() const noexcept { return last_P_z_; }
    /// @brief \(\sum F_z\) on piston atoms before redistribution [eV/Å].
    double last_F_z_atoms() const noexcept { return last_F_z_atoms_; }
    /// @brief Net force including \(F_{\mathrm{ext}}\) (+ optional damp) [eV/Å].
    double last_F_net() const noexcept { return last_F_net_; }
    /// @brief Area \(A=L_x L_y\) used last step [Å²].
    double last_area() const noexcept { return last_area_; }
    /// @brief COM \(z\) of piston atoms last step [Å].
    double last_z_com() const noexcept { return last_z_com_; }
    /// @brief Total piston mass last step [amu].
    double last_mass() const noexcept { return last_mass_; }

  private:
    double P_target_;
    std::optional<double> tau_damp_;
    double nktv2p_ = 1.0; ///< The run's nktv2p (pressure → energy/volume).
    double ftm2v_ = 1.0;  ///< The run's ftm2v, cached at build().
    void resolve_rows_(const cpu::Frame& f, int n_owned);
    void snapshot_xy_offsets_(const cpu::Frame& f);
    void apply_forces_(cpu::Frame& f);
    void enforce_rigid_(cpu::Frame& f, bool update_positions);

    int type_id_;
    Side side_;

    std::vector<int> rows_;
    /// Per-tag \((x,y)\) offsets from COM at build [Å] (rigid in plane).
    std::unordered_map<TagInt, std::array<StorageReal, 2>> xy_off_by_tag_;
    /// Per-tag \(z\) offset from COM at build [Å].
    std::unordered_map<TagInt, StorageReal> z_off_by_tag_;

    double last_P_z_ = 0.0;
    double last_F_z_atoms_ = 0.0;
    double last_F_net_ = 0.0;
    double last_area_ = 0.0;
    double last_z_com_ = 0.0;
    double last_mass_ = 0.0;
    double last_vz_com_ = 0.0;
};

} // namespace ATV::cpu::md
