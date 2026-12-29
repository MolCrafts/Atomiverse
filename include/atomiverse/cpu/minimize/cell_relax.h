/// @file cpu/minimize/cell_relax.h
/// @brief Isotropic variable-cell relaxation Optimizer.
///
/// Reads Voigt stress on `kStress` and isotropically scales the Box
/// (+ affine atom coordinates) toward a target pressure \(P_{\mathrm{target}}\).
///
/// `kStress` is the **extensive Voigt virial [eV]** for every producer
/// (core/frame_schema.h), so \(P=\mathrm{tr}(\sigma)/(3V)\) unconditionally.
///
/// Termination is **not** ForceConverged by default — use
/// `cpu::PressureConverged` or `cpu::StressConverged`. Atom positions only
/// scale affinely with the cell; non-affine atomic forces are not minimized.
/// Published force/displacement metrics retain eV/Å and Å units.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/optimizer.h"

namespace ATV::cpu::minimizer
{

/// @brief Isotropic cell steepest-descent Optimizer.
class IsotropicCellRelax : public Optimizer
{
  public:
    /// @brief Construct with zero target pressure and default step gains.
    IsotropicCellRelax() = default;

    /// @param P_target Target pressure [style pressure].
    /// @param alpha Relative scale gain (dimensionless).
    explicit IsotropicCellRelax(double P_target, double alpha = 0.05);

    /// @brief Choose the cell step s − 1 = alpha0 (P − P_target) / bulk_mod, capped at max_scale.
    /// @param alpha0 Relative scale gain (dimensionless, > 0).
    /// @param max_scale Cap on |s − 1| per step (dimensionless, in [0, 1)).
    /// @param bulk_mod Soft bulk modulus [style pressure] (> 0); empty is 1 eV/Å³ in the run's
    ///        style (1.6e6 bar, 1.58e6 atm, 1 in lj).
    /// @throws std::invalid_argument when a value is out of range.
    void set_cell_step(double alpha0, double max_scale = 0.05, std::optional<double> bulk_mod = {});

    /// @brief Target pressure.
    /// @return Target [style pressure].
    [[nodiscard]] double P_target() const { return P_target_; }
    /// @brief Dimensionless gain of one cell step.
    /// @return Relative change per unit of pressure residual over bulk modulus.
    [[nodiscard]] double alpha0() const { return alpha0_; }
    /// @brief Largest cell change of one step.
    /// @return Cap on |s − 1| (dimensionless).
    [[nodiscard]] double max_scale() const { return max_scale_; }
    /// @brief Soft bulk modulus chosen by the caller.
    /// @return Modulus [style pressure]; empty means 1 eV/Å³ in the run's style.
    [[nodiscard]] std::optional<double> bulk_mod() const { return bulk_mod_; }

    [[nodiscard]] std::string name() const override { return "isotropic_cell_relax"; }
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

    /// @brief Latest pressure residual |P − P_target| [style pressure].
    [[nodiscard]] double pressure_residual() const { return p_residual_; }

    /// @brief Latest pressure [style pressure].
    [[nodiscard]] double pressure() const { return pressure_; }

  private:
    [[nodiscard]] double pressure_from_frame_(const Frame& f) const;

    double P_target_ = 0.0;
    double alpha0_ = 0.05;
    double max_scale_ = 0.05;
    std::optional<double> bulk_mod_;

    double pressure_ = 0;
    double p_residual_ = 0;
    double scale_step_ = 1.0;            ///< Multiplicative scale to apply at line_search.
    double max_disp_ = 0, rms_disp_ = 0; ///< Actual affine displacement [Å].
    double energy_prev_ = 0;
    BigInt step_ = 0;
    bool has_prev_ = false;
};

} // namespace ATV::cpu::minimizer
