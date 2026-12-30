/// @file cpu/montecarlo/transmutation_move.h
/// @brief Single-site semigrand proposal.
#pragma once

#include <string>
#include <vector>

#include "atomiverse/core/binding.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/component/mover.h"

namespace ATV::cpu::mc
{
/// @brief Flip one uniformly selected A or B force-field label at fixed N.
class TransmutationMove final : public cpu::Mover
{
  public:
    /// @brief Select two distinct nonnegative type IDs for equal-mass sites.
    /// @param type_a Reference type A.
    /// @param type_b Type B favoured by positive μ_B − μ_A.
    TransmutationMove(int type_a, int type_b);

    /// @brief Reference force-field type.
    /// @return The configured type A ID.
    [[nodiscard]] int type_a() const noexcept { return type_a_; }
    /// @brief Force-field type favoured by positive μ_B − μ_A.
    /// @return The configured type B ID.
    [[nodiscard]] int type_b() const noexcept { return type_b_; }

    /// @brief The mass check and uniform draw both require the full A and B population.
    [[nodiscard]] bool requires_full_frame() const override { return true; }
    /// @brief Component identifier.
    [[nodiscard]] std::string name() const override { return "transmutation"; }
    /// @brief Propose before scoring the trial.
    [[nodiscard]] std::vector<DefaultBinding> default_bindings() const override
    {
        return {ATV::make_binding(ATV::sampling::Phase::propose, 0)};
    }

    /// @brief Validate the unbonded Frame and index eligible owned sites.
    void build(const cpu::BuildContext& ctx) override;
    /// @brief Record one row and flip only its force-field label.
    void launch(const cpu::LaunchContext& ctx) override;
    /// @brief Release the row selection when the chain ends.
    void destroy(const cpu::DestroyContext& /*unused*/) override { sites_.clear(); }

  private:
    int type_a_;
    int type_b_;
    std::vector<LocalInt> sites_;
};
} // namespace ATV::cpu::mc
