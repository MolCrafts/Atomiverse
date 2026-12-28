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

#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/component/optimizer.h"

namespace ATV::cpu::minimizer
{

/// @brief Isotropic cell steepest-descent Optimizer.
class IsotropicCellRelax : public Optimizer
{
  public:
    double P_target = 0.0;                  ///< Target pressure [style pressure] (0 = vacuum/zero stress).
    double alpha0 = 0.05;                   ///< Relative scale step gain (dimensionless).
    double max_scale = 0.05;                ///< Cap on |s−1| per step (dimensionless).
    double bulk_mod = units::kStyleDefault; ///< Soft bulk modulus [style pressure]; `units::kStyleDefault`
    ///< (the default) is 1 eV/Å³ in the run's style (1.6e6 bar, 1.58e6 atm;
    ///< 1 in lj).

    /// @brief Construct with zero target pressure and default step gains.
    IsotropicCellRelax() = default;

    /// @param P_target Target pressure [style pressure].
    /// @param alpha Relative scale gain (dimensionless).
    explicit IsotropicCellRelax(double P_target, double alpha = 0.05);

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

    double pressure_ = 0;
    double p_residual_ = 0;
    double scale_step_ = 1.0;            ///< Multiplicative scale to apply at line_search.
    double max_disp_ = 0, rms_disp_ = 0; ///< Actual affine displacement [Å].
    double energy_prev_ = 0;
    BigInt step_ = 0;
    bool has_prev_ = false;
};

} // namespace ATV::cpu::minimizer
