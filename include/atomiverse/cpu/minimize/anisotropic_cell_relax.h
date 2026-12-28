/// @file cpu/minimize/anisotropic_cell_relax.h
/// @brief Orthorhombic anisotropic cell relax (independent s_x,s_y,s_z).
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/stage.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/component/optimizer.h"

namespace ATV::cpu::minimizer
{

/// @brief Diagonal-cell steepest-descent Optimizer (anisotropic skeleton).
///
/// Reads Voigt stress on `kStress`; independently scales axes toward
/// target pressure \(P_{\mathrm{target}}\) (same on each axis for v1).
///
/// `kStress` is the **extensive Voigt virial [eV]** for every producer
/// (core/frame_schema.h), so the per-axis pressure is σ_dd/V
/// unconditionally. Axes may be masked out (`relax_x/y/z`) for constrained
/// variable-cell runs: a masked axis is never scaled and never enters the
/// residual. Use StressConverged with the same axis mask for termination.
/// Published force/displacement metrics retain eV/Å and Å units; this optimizer
/// does not minimize non-affine atomic forces.
class AnisotropicCellRelax : public Optimizer
{
  public:
    double P_target = 0.0;                  ///< Target pressure [style pressure].
    double alpha0 = 0.05;                   ///< Scale gain (dimensionless).
    double max_scale = 0.05;                ///< Cap on |s−1| per axis.
    double bulk_mod = units::kStyleDefault; ///< Soft bulk modulus [style pressure]; `units::kStyleDefault`
    ///< (the default) is 1 eV/Å³ in the run's style (1.6e6 bar, 1.58e6 atm;
    ///< 1 in lj).
    bool relax_x = true; ///< Relax the x box edge.
    bool relax_y = true; ///< Relax the y box edge.
    bool relax_z = true; ///< Relax the z box edge.

    AnisotropicCellRelax() = default;
    explicit AnisotropicCellRelax(double P_target_ev_a3, double alpha = 0.05);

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
    double pressure_ = 0;
    double p_residual_ = 0;
    double sx_ = 1, sy_ = 1, sz_ = 1;
    double max_disp_ = 0, rms_disp_ = 0; ///< Actual affine displacement [Å].
    double energy_prev_ = 0;
    BigInt step_ = 0;
    bool has_prev_ = false;
};

} // namespace ATV::cpu::minimizer
