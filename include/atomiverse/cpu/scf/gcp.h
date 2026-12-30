/// @file cpu/scf/gcp.h
/// @brief Molecular geometrical counterpoise correction.
#pragma once

#include "atomiverse/core/dispersion/internal/d3_zero.h"
#include "atomiverse/cpu/component/pair_evaluator.h"
#include <vector>

namespace ATV::cpu::scf
{
/// @brief Add the isolated molecule's geometrical counterpoise energy and forces.
/// Supply real nuclei in atoms.atomic_number and a half list covering 60 Bohr.
/// No electronic solve, dispersion, short-range basis correction or stress.
class GCP final : public cpu::PairPotential
{
  public:
    /// @brief Joint basis and method fit for the correction.
    enum class Method
    {
        HF3c,  ///< HF/MINIX without damping.
        PBEh3c ///< Damped modified def2-mSVP fit.
    };

    /// @brief Select the basis correction.
    /// @param method Required parameterization.
    explicit GCP(Method method);
    /// @brief Read the parameterization. @return The selected fit.
    [[nodiscard]] Method method() const { return method_; }
    /// @brief Component name. @return "gcp".
    [[nodiscard]] std::string name() const override { return "gcp"; }
    /// @brief Molecular images must have local owners. @return true.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Each call reads the current geometry. @return true.
    [[nodiscard]] bool trial_invariant() const override { return true; }
    /// @brief Accept edits at setup. @param changes Edited fields. @return true.
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @brief Convert the fixed cutoff. @param run Driver units. @return Bohr to run length.
    [[nodiscard]] units::Conversion cutoff_conversion(const units::UnitSystem& run) const override;
    /// @brief Declare image coordinates. @return Fields read on ghost rows.
    [[nodiscard]] std::span<const GhostField> declare_ghosts() const override;
    /// @brief Prepare molecular storage. @param ctx Parent setup.
    void build(const BuildContext& ctx) override;
    /// @brief Refresh after edits. @param changes Edited fields. @param ctx Parent setup.
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;

  private:
    void compute(const LaunchContext& ctx) override;
    const Method method_;
    dispersion::internal::D3Units units_{};
    std::vector<int> species_;
    std::vector<Vec3> positions_, forces_;
};
} // namespace ATV::cpu::scf
