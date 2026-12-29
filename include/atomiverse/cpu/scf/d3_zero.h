/// @file cpu/scf/d3_zero.h
/// @brief Isolated two-body D3(0) correction.
#pragma once
#include "atomiverse/cpu/component/potential.h"
#include <memory>
#include <string>

namespace ATV::cpu::scf
{
/// @brief Geometry-only D3(0) Potential for elemental Z=1..103.
/// Add once beside the electronic evaluator. Uses the run's physical units,
/// ignores the box and supplies no ATM term or stress.
class D3Zero final : public cpu::Potential
{
  public:
    /// @brief Construct with PBE defaults and hard cutoffs.
    /// @param s6 C6 scale (dimensionless).
    /// @param s8 C8 scale (dimensionless).
    /// @param rs6 Sixth-order radius scale (dimensionless).
    /// @param rs8 Eighth-order radius scale (dimensionless).
    /// @param cn_cutoff Coordination cutoff [Bohr].
    /// @param pair_cutoff Two-body cutoff [Bohr].
    explicit D3Zero(double s6 = 1, double s8 = 0.722, double rs6 = 1.217, double rs8 = 1, double cn_cutoff = 40,
                    double pair_cutoff = 60);
    ~D3Zero() override;
    D3Zero(D3Zero&&) noexcept;
    D3Zero& operator=(D3Zero&&) = delete;
    D3Zero(const D3Zero&) = delete;
    D3Zero& operator=(const D3Zero&) = delete;

    /// @brief Component name. @return "d3zero".
    [[nodiscard]] std::string name() const override { return "d3zero"; }
    /// @brief Coordination needs the entire molecule. @return true.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Reversible trials need only geometry. @return true.
    [[nodiscard]] bool trial_invariant() const override { return true; }
    /// @brief Accept edits at setup. @param changes Edited fields. @return true.
    [[nodiscard]] bool supports_input_changes(InputChange /*changes*/) const override { return true; }
    /// @brief Prepare storage and conversions. @param ctx Parent setup.
    void build(const BuildContext& ctx) override;
    /// @brief Resize after edits. @param changes Edited fields. @param ctx Parent setup.
    void invalidate_inputs(InputChange changes, const BuildContext& ctx) override;
    /// @brief Accumulate energy and requested forces. @param ctx Parent execution.
    void launch(const LaunchContext& ctx) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const double s6_, s8_, cn_cutoff_, pair_cutoff_;
};
} // namespace ATV::cpu::scf
