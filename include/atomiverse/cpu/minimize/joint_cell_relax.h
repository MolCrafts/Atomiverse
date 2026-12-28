/// @file cpu/minimize/joint_cell_relax.h
/// @brief Joint atom + isotropic cell steepest-descent Optimizer (CPU).
///
/// Each iteration: (1) steepest-descent atom step along forces,
/// (2) isotropic volume scale from virial pressure toward P_target.
/// Compose ForceConverged + PressureConverged for termination.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/optimizer.h"

namespace ATV::cpu::minimizer
{

/// @brief Joint isotropic cell + atom steepest-descent Optimizer.
class JointIsotropicRelax : public Optimizer
{
  public:
    /// @brief Construct with zero target pressure and default steps.
    JointIsotropicRelax() = default;

    /// @param P_target Target pressure [style pressure].
    /// @param atom_step Atom step along the unit force [Å].
    explicit JointIsotropicRelax(double P_target, double atom_step = 0.01);

    /// @brief Choose the cell step s − 1 = alpha0 (P − P_target) / bulk_mod, capped at max_scale.
    /// @param alpha0 Relative scale gain (dimensionless, ≥ 0, zero keeps the cell).
    /// @param max_scale Cap on |s − 1| per step (dimensionless, in [0, 1)).
    /// @param bulk_mod Soft bulk modulus [style pressure] (> 0); empty is 1 eV/Å³ in the run's
    ///        style (1.6e6 bar, 1.58e6 atm, 1 in lj).
    /// @throws std::invalid_argument when a value is out of range.
    void set_cell_step(double alpha0, double max_scale = 0.05, std::optional<double> bulk_mod = {});

    /// @brief Target pressure.
    /// @return Target [style pressure].
    [[nodiscard]] double P_target() const { return P_target_; }
    /// @brief Atom step along the unit force.
    /// @return Step length [Å].
    [[nodiscard]] double atom_step() const { return atom_step_; }
    /// @brief Dimensionless gain of one cell step.
    /// @return Relative change per unit of pressure residual over bulk modulus.
    [[nodiscard]] double alpha0() const { return alpha0_; }
    /// @brief Largest cell change of one step.
    /// @return Cap on |s − 1| (dimensionless).
    [[nodiscard]] double max_scale() const { return max_scale_; }
    /// @brief Soft bulk modulus chosen by the caller.
    /// @return Modulus [style pressure]; empty means 1 eV/Å³ in the run's style.
    [[nodiscard]] std::optional<double> bulk_mod() const { return bulk_mod_; }

    [[nodiscard]] std::string name() const override { return "joint_isotropic_relax"; }
    /// @brief Reads the system stress (kStress) every iteration.
    /// @return True.
    [[nodiscard]] bool requires_system_stress() const override { return true; }

    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::minimizer::Phase::search_direction, 0),
                ATV::make_binding(ATV::minimizer::Phase::line_search, 0),
                ATV::make_binding(ATV::minimizer::Phase::convergence_check, 0)};
    }

    void build(const BuildContext& ctx) override;
    void launch(const LaunchContext& ctx) override;

    [[nodiscard]] double pressure() const { return pressure_; }
    [[nodiscard]] double pressure_residual() const { return p_residual_; }
    [[nodiscard]] double max_force() const { return max_force_; }

  private:
    static double pressure_from_frame_(const Frame& f);

    double P_target_ = 0.0;
    double atom_step_ = 0.01;
    double alpha0_ = 0.05;
    double max_scale_ = 0.05;
    std::optional<double> bulk_mod_;

    double pressure_ = 0;
    double p_residual_ = 0;
    double max_force_ = 0;
    double max_disp_ = 0, rms_disp_ = 0;
    double scale_step_ = 1.0;
    double energy_prev_ = 0;
    bool has_prev_ = false;
    BigInt step_ = 0;
};

} // namespace ATV::cpu::minimizer
