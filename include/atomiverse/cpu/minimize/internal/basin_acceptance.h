#pragma once

#include "atomiverse/cpu/driver/outcome_policy.h"

namespace ATV::cpu::minimizer::internal
{

// MC's Metropolis expects an atom transaction. Here a whole quench can
// fail, and the caller owns isolated Frames until the decision is final.
struct BasinAcceptance final : OutcomePolicy
{
    explicit BasinAcceptance(double walk_temperature) : temperature(walk_temperature) {}
    [[nodiscard]] const char* name() const override { return "basin_metropolis"; }
    void on_start(const LoopState& state) override;
    Outcome after_stages(const LoopState& state) override;

    double temperature;
    std::mt19937_64 rng;
    bool converged = false;
    double thermal = 0, energy = 0, lowest = 0, probability = 0;
    BigInt attempts = 0, accepted = 0;
    bool last_accepted = false, improved = false;
};
} // namespace ATV::cpu::minimizer::internal
