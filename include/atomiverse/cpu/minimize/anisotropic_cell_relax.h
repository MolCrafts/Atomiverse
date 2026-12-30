/// @file cpu/minimize/anisotropic_cell_relax.h
/// @brief Orthorhombic anisotropic cell relax (independent s_x,s_y,s_z).
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/driver/stress_target.h"

namespace ATV::cpu::minimizer
{

/// @brief Steepest-descent optimizer for the diagonal of the cell.
///
/// Each selected edge follows its own pressure error. Scalar pressure
/// accepts an independent axis mask. With component pressures Minimize
/// also judges precisely the selected axes. Motion is purely affine.
class AnisotropicCellRelax : public Optimizer
{
  public:
    /// @brief Construct with zero target pressure and default step gains.
    AnisotropicCellRelax() = default;
    /// @param P_target Target pressure [style pressure], the same on every axis.
    /// @param alpha Relative scale gain (dimensionless).
    explicit AnisotropicCellRelax(double P_target, double alpha = 0.05);

    /// @brief Choose independent normal pressures and active axes.
    /// @param target xx, yy, zz pressures [style pressure], empty freezes an edge.
    explicit AnisotropicCellRelax(StressTarget::Diagonal target) : target_(target), component_target_(true) {}

    /// @brief Choose the cell step s − 1 = alpha0 (P − P_target) / bulk_mod, capped at max_scale.
    /// @param alpha0 Relative scale gain (dimensionless, > 0).
    /// @param max_scale Cap on |s − 1| per axis (dimensionless, in [0, 1)).
    /// @param bulk_mod Soft bulk modulus [style pressure] (> 0); empty is 1 eV/Å³ in the run's
    ///        style (1.6e6 bar, 1.58e6 atm, 1 in lj).
    /// @throws std::invalid_argument when a value is out of range.
    void set_cell_step(double alpha0, double max_scale = 0.05, std::optional<double> bulk_mod = {});
    /// @brief Choose the box edges that may change.
    /// @param x Relax the x edge.
    /// @param y Relax the y edge.
    /// @param z Relax the z edge.
    /// @throws std::invalid_argument when every edge is frozen.
    void set_relaxed_axes(bool x, bool y, bool z);

    /// @brief Selected normal pressures.
    /// @return The objective shared with the stress criterion.
    [[nodiscard]] const StressTarget& target() const { return target_; }
    /// @brief Whether the criterion must follow the component selection.
    /// @return True for independent target pressures.
    [[nodiscard]] bool has_component_target() const { return component_target_; }
    /// @brief Uniform pressure for the scalar constructor.
    /// @return Target [style pressure].
    [[nodiscard]] double P_target() const;
    /// @brief Dimensionless gain of one cell step.
    /// @return Relative change per unit of pressure residual over bulk modulus.
    [[nodiscard]] double alpha0() const { return alpha0_; }
    /// @brief Largest cell change of one step.
    /// @return Cap on |s − 1| per axis (dimensionless).
    [[nodiscard]] double max_scale() const { return max_scale_; }
    /// @brief Soft bulk modulus chosen by the caller.
    /// @return Modulus [style pressure]; empty means 1 eV/Å³ in the run's style.
    [[nodiscard]] std::optional<double> bulk_mod() const { return bulk_mod_; }
    /// @brief Box edges that may change.
    /// @return Flags in x, y, z order.
    [[nodiscard]] std::array<bool, 3> relaxed_axes() const
    {
        const auto& p = target_.values();
        return {p[0].has_value(), p[1].has_value(), p[2].has_value()};
    }

    [[nodiscard]] std::string name() const override { return "anisotropic_cell_relax"; }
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

    [[nodiscard]] double pressure_residual() const { return p_residual_; }
    [[nodiscard]] double pressure() const { return pressure_; }

  private:
    StressTarget target_{0.};
    bool component_target_ = false;
    double alpha0_ = 0.05;
    double max_scale_ = 0.05;
    std::optional<double> bulk_mod_;

    double pressure_ = 0;
    double p_residual_ = 0;
    double sx_ = 1, sy_ = 1, sz_ = 1;
    double max_disp_ = 0, rms_disp_ = 0; ///< Actual affine displacement [Å].
    double energy_prev_ = 0;
    BigInt step_ = 0;
    bool has_prev_ = false;
};

} // namespace ATV::cpu::minimizer
