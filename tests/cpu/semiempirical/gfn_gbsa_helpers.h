/// @file tests/cpu/semiempirical/gfn_gbsa_helpers.h
/// @brief Check the solvent gradient along a reference SCC solution.
#pragma once

#include "atomiverse/core/unit_constants.h"
#include <array>
#include <gtest/gtest.h>
#include <utility>

namespace atv_test::semiempirical
{
// Compare dGsolv/dx along the reference SCC solution. This includes both
// the explicit gradient and the potential times the response of the charges.
// A 0.002 Angstrom interval limits the effect of rounding charges to 1e-8 e
// to less than 0.001 eV/Angstrom at the molecular reaction potentials.
template <std::size_t N>
void check_response(const std::pair<double, std::array<double, N>>& derivatives, const std::array<double, N>& minus,
                    const std::array<double, N>& plus, double g_minus, double g_plus)
{
    constexpr double span = .002;
    const auto& [explicit_gradient, potential] = derivatives;
    double slope = explicit_gradient * ATV::units::kAngstromInBohr;
    for (std::size_t i = 0; i < N; ++i)
        slope += potential[i] * (plus[i] - minus[i]) / span;
    EXPECT_NEAR(slope * ATV::units::kHartreeInEv, (g_plus - g_minus) * ATV::units::kHartreeInEv / span, 1e-3);
}
} // namespace atv_test::semiempirical
