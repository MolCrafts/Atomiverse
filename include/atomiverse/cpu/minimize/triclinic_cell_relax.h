/// @file cpu/minimize/triclinic_cell_relax.h
/// @brief Full-cell (including shear) stress-driven relax Optimizer (CPU).
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "atomiverse/core/mat3.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/driver/stress_target.h"

namespace ATV::cpu::minimizer
{

/// @brief Strain cell by ε ∝ σ toward selected pressures (0 K geometry).
///
/// Uses full Voigt stress; updates `box` via \(h \leftarrow (I+ε)h\) and
/// affinely maps atom positions. Engineering shear is split equally across symmetric entries before clipping.
class TriclinicCellRelax : public Optimizer
{
  public:
    /// @brief Construct with the default step gains.
    TriclinicCellRelax() = default;
    /// @brief Choose the strain step ε = alpha0 (σ − target) / bulk_mod, capped at max_strain.
    /// @param alpha0 Strain gain (dimensionless, > 0).
    /// @param max_strain Cap on |ε_αβ| per step (dimensionless, > 0).
    /// @param bulk_mod Soft modulus [style pressure] (> 0); empty is 1 eV/Å³ in the run's style
    ///        (1.6e6 bar, 1.58e6 atm, 1 in lj).
    /// @throws std::invalid_argument when a value is out of range.
    explicit TriclinicCellRelax(double alpha0, double max_strain = 0.05, std::optional<double> bulk_mod = {});

    /// @brief Choose component pressures and the strain step.
    /// @param target Active pressures in Voigt order.
    /// @param alpha0 Dimensionless gain.
    /// @param max_strain Per-entry cap on absolute strain.
    /// @param bulk_mod Modulus [style pressure].
    explicit TriclinicCellRelax(StressTarget target, double alpha0 = 0.02, double max_strain = 0.05,
                                std::optional<double> bulk_mod = {});

    /// @brief Objective shared with StressConverged.
    /// @return Selected component pressures.
    [[nodiscard]] const StressTarget& target() const { return target_; }

    /// @brief Dimensionless strain gain.
    /// @return Strain per unit of stress over modulus.
    [[nodiscard]] double alpha0() const { return alpha0_; }
    /// @brief Largest strain component of one step.
    /// @return Cap on |ε_αβ| (dimensionless).
    [[nodiscard]] double max_strain() const { return max_strain_; }
    /// @brief Soft modulus chosen by the caller.
    /// @return Modulus [style pressure]; empty means 1 eV/Å³ in the run's style.
    [[nodiscard]] std::optional<double> bulk_mod() const { return bulk_mod_; }

    [[nodiscard]] std::string name() const override { return "triclinic_cell_relax"; }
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

    /// @brief Largest absolute strain entry of the step.
    /// @return Dimensionless strain after clipping.
    [[nodiscard]] double applied_strain() const { return strain_; }
    /// @brief Largest selected stress error at the last measurement.
    /// @return Absolute pressure error [style pressure].
    [[nodiscard]] double stress_residual() const { return residual_; }

  private:
    double alpha0_ = 0.02;
    double max_strain_ = 0.05;
    std::optional<double> bulk_mod_;

    StressTarget target_;
    Mat3 deformation_ = Mat3::identity();
    double strain_ = 0;
    double max_disp_ = 0, rms_disp_ = 0;
    double residual_ = 0;
    double energy_prev_ = 0;
    BigInt step_ = 0;
    bool has_prev_ = false;
};

} // namespace ATV::cpu::minimizer
