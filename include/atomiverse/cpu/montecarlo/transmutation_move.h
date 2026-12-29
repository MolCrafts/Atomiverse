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
