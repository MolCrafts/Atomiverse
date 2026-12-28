/// @file cpu/dynamics/parrinello_rahman_npt.h
/// @brief CPU MTK–Parrinello–Rahman NPT integrator with full cell-matrix DOFs.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/timestep_protocol.h"

namespace ATV::cpu::md
{

/// @brief Martyna–Tobias–Klein NPT with full cell-matrix (Parrinello–Rahman) DOFs.
///
/// Extends the diagonal MTK barostat of @ref NoseHooverNH to a symmetric
/// strain-rate tensor \(\dot{\varepsilon}\) (six independent components:
/// xx, yy, zz, xy, xz, yz). The cell updates as
/// \(\mathbf{h}\leftarrow\exp(\dot{\varepsilon}\,dt)\,\mathbf{h}\), so shear
/// (tilt) degrees of freedom evolve under the internal stress tensor.
///
/// External stress is hydrostatic at `P_target` (positive \(\Leftrightarrow\)
/// compressive). On a cubic isotropic start the three diagonal rates stay
/// near-equal and shear rates remain noise-bounded — recovering the isotropic
/// MTK limit of `NoseHooverNH` statistically at the same \((T,P,\tau)\).
///
/// Phase binding matches `NoseHooverNH`:
///
///   * `initial_integrate @ 0`  — front Trotter half
///   * `final_integrate   @ 0`  — second velocity kick
///   * `end_of_step      @ -40` — rear Trotter half (after `Reduce`)
///
/// **Replaces** (do not add alongside) `VelocityVerlet`, `NoseHoover`, and
/// `Barostat`. Writes the MTK extended Hamiltonian to `kConserved` each step.
///
/// References: Parrinello & Rahman, *J. Appl. Phys.* **52**, 7182 (1981);
/// Martyna, Tobias, Klein, *J. Chem. Phys.* **101**, 4177 (1994);
/// Shinoda, Shiga, Mikami, *Phys. Rev. B* **69**, 134103 (2004).
class ParrinelloRahmanNPT : public cpu::Integrator, public cpu::TimestepProvider
{
  public:
    /// @brief Construct a flexible-cell MTK NPT integrator.
    /// @param T_target Target temperature [K].
    /// @param P_target Target hydrostatic pressure [style
    ///                 pressure](`+trace (σ)/(3V)`, positive ⇔ compressive).
    ///                 The run's pressure unit (metal: bar, real: atm).
    /// @param tau_T Thermostat coupling time [fs].
    /// @param tau_P Barostat coupling time [fs].
    /// @param dt       Timestep [fs].
    /// @param W_cell   Optional barostat mass \(W\) [eV·fs²], > 0. When
    ///                 absent, the MTK mass \((N_f+3)\,kT\,\tau_P^2\).
    ParrinelloRahmanNPT(double T_target, double P_target, double tau_T, double tau_P, double dt,
                        std::optional<double> W_cell = {});

    /// @brief Damp the momenta of both Nosé–Hoover chains.
    /// @param drag Dimensionless factor >= 0 (default 0, no damping).
    void set_drag(double drag);
    /// @return Chain damping factor.
    [[nodiscard]] double drag() const noexcept { return drag_; }

    /// @brief Choose the lengths of the Nosé–Hoover chains (default 3 and 3)
    ///        before the first run.
    /// @param mtchain Atom chain, >= 1.
    /// @param mpchain Barostat chain, >= 1.
    void set_chains(int mtchain, int mpchain);
    /// @return Length of the atom chain.
    [[nodiscard]] int mtchain() const noexcept { return mtchain_; }
    /// @return Length of the barostat chain.
    [[nodiscard]] int mpchain() const noexcept { return mpchain_; }

    [[nodiscard]] bool requires_system_stress() const override { return true; }
    [[nodiscard]] std::string name() const override { return "parrinello_rahman_npt"; }
    [[nodiscard]] const cpu::TimestepProvider* as_timestep_provider() const override { return this; }
    /// @brief Published nuclear timestep [fs] (the constructor `dt`).
    [[nodiscard]] double timestep() const override { return dt_; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::md::Phase::initial_integrate, 0),
                ATV::make_binding(ATV::md::Phase::final_integrate, 0),
                ATV::make_binding(ATV::md::Phase::end_of_step, -40)};
    }

    void build(const cpu::BuildContext& ctx) override;
    void launch(const cpu::LaunchContext& ctx) override;

    /// @brief Live strain-rate tensor \(\dot{\varepsilon}\) [1/fs] (diagnostic).
    [[nodiscard]] const Mat3& strain_rate() const { return eps_dot_; }
    /// @brief Alias of @ref strain_rate.
    [[nodiscard]] const Mat3& cell_velocity() const { return eps_dot_; }

  private:
    double nktv2p_ = 1.0; ///< The run's nktv2p (pressure → energy/volume).
    double T_target_;
    double P_target_;
    double tau_T_;
    double tau_P_;
    double dt_;
    std::optional<double> W_override_;
    double drag_ = 0.0;
    int mtchain_ = 3;
    int mpchain_ = 3;

    double tdrag_factor_ = 1.0;
    double pdrag_factor_ = 1.0;

    int n_dof_ = 0;
    double kT_ = 0.0;
    std::vector<double> Q_t_;
    std::vector<double> Q_b_;
    double W_ = 0.0; ///< Barostat mass [eV·fs²] (isotropic total).

    std::vector<double> eta_t_dot_;
    std::vector<double> eta_t_;
    std::vector<double> eta_b_dot_;
    std::vector<double> eta_b_;
    /// @brief Symmetric strain-rate tensor [1/fs].
    Mat3 eps_dot_{};

    double KE_global_ = 0.0;

    [[nodiscard]] double compute_global_KE(const cpu::LaunchContext& ctx) const;
    [[nodiscard]] std::array<double, 3> compute_axis_KE(const cpu::LaunchContext& ctx) const;
    void nhc_atoms_half(const cpu::LaunchContext& ctx, double half_dt);
    void nhc_baro_half(double half_dt);
    void update_eps_dot(const cpu::LaunchContext& ctx, double half_dt);
    void scale_v_by_baro(const cpu::LaunchContext& ctx, double half_dt);
    void kick_v_by_force(const cpu::LaunchContext& ctx, double half_dt);
    void propagate_x_and_box(const cpu::LaunchContext& ctx);
    [[nodiscard]] double extended_hamiltonian(const cpu::LaunchContext& ctx) const;
};

} // namespace ATV::cpu::md
