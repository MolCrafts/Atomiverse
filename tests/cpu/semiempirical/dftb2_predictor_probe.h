/// @file tests/cpu/semiempirical/dftb2_predictor_probe.h
/// @brief Seed a single SCC iteration with independent reference populations.
#pragma once

#include "../../../src/cpu/semiempirical/dftb2_workspace.h"

#include <algorithm>
#include <functional>
#include <span>
#include <vector>

#include <gtest/gtest.h>

namespace ATV::cpu::semiempirical::internal
{
struct Dftb2PredictorProbe
{
    // Constant history predicts the pinned charges exactly. The SCC variable
    // is the electron excess, opposite in sign to the net atomic charge.
    static void seed(DFTB2& method, const Frame& frame, std::span<const double> charges,
                     const std::vector<double>& spins = {})
    {
        ASSERT_EQ(charges.size(), static_cast<std::size_t>(frame.nlocal()));
        method.reset_predictor();
        auto& w = *method.workspace_;
        w.prepare_spin(frame);
        w.predictor_species = w.spin_species;
        std::vector<double> dq(charges.size());
        std::ranges::transform(charges, dq.begin(), std::negate{});
        ASSERT_TRUE(spins.empty() || spins.size() + dq.size() == w.accepted.size());
        w.accept(dq, spins);
        for (std::size_t i = 0; i < w.weights.size(); ++i)
            w.record(false);
    }
};
} // namespace ATV::cpu::semiempirical::internal
