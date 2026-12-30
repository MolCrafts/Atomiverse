#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numeric>

namespace ATV::cpu::scf::internal
{
namespace
{
using Vector = std::vector<double>;
TEST(ChargedDavidson, ChargedDavidsonFindsLowerDisconnectedSatellite)
{
    // The coordinate seeds are exact eigenvectors. The omitted block
    // [[5, 6], [6, 6]] has characteristic polynomial x^2 - 11x - 6.
    Vector diagonal(49);
    std::iota(diagonal.begin(), diagonal.end(), 1.);
    const auto apply = [&](const Vector& x) {
        Vector y(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            y[i] = diagonal[i] * x[i];
        y[4] += 6 * x[5];
        y[5] += 6 * x[4];
        return y;
    };
    const auto result = charged_davidson<UIPADC3Result, true>(diagonal, 1, apply, 1);
    ASSERT_EQ(result.energy_ev.size(), 1u);
    EXPECT_NEAR(result.energy_ev.front() / units::kHartreeInEv, (11 - std::sqrt(145.)) / 2, 1e-12);
    ASSERT_EQ(result.residual_norm_ha.size(), 1u);
    EXPECT_LE(result.residual_norm_ha.front(), 1e-9);
}
TEST(ChargedDavidson, ChargedDavidsonPreservesSignedDegenerateRoots)
{
    auto result = charged_davidson<EOMEACCSDResult>({2, -1, -1}, 3,
                                                    [](const Vector& x) { return Vector{2 * x[0], -x[1], -x[2]}; });
    EXPECT_EQ(result.energy_ev, (Vector{-units::kHartreeInEv, -units::kHartreeInEv, 2 * units::kHartreeInEv}));
    EXPECT_EQ(result.residual_norm_ha, Vector(3));
}
TEST(ChargedDavidson, ChargedDavidsonRejectsInvalidRootCounts)
{
    for (int roots : {-1, 0, 3})
    {
        EXPECT_THROW(charged_davidson<EOMEACCSDResult>({1, 1}, roots, [](const Vector& x) { return x; }),
                     std::invalid_argument);
    }
}
TEST(ChargedDavidson, ChargedDavidsonRejectsComplexPair)
{
    EXPECT_THROW(charged_davidson<EOMEACCSDResult>({0, 0}, 1, [](const Vector& x) { return Vector{-x[1], x[0]}; }),
                 std::runtime_error);
}
} // namespace
} // namespace ATV::cpu::scf::internal
