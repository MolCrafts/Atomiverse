#include "atomiverse/cpu/scf/eom_ea_ccsd.h"
#include "atomiverse/cpu/scf/internal/charged_davidson.h"
#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal {
namespace {
using Vector = std::vector<double>;
TEST(ChargedDavidson, ChargedDavidsonPreservesSignedDegenerateRoots) {
    auto result =
        charged_davidson<EOMEACCSDResult>({2, -1, -1}, 3, [](const Vector& x) {
            return Vector{2 * x[0], -x[1], -x[2]};
        });
    EXPECT_EQ(result.energy_ev,
              (Vector{-units::kHartreeInEv, -units::kHartreeInEv,
                      2 * units::kHartreeInEv}));
    EXPECT_EQ(result.residual_norm_ha, Vector(3));
}
TEST(ChargedDavidson, ChargedDavidsonRejectsInvalidRootCounts) {
    for (int roots : {-1, 0, 3})
        EXPECT_THROW(charged_davidson<EOMEACCSDResult>(
                         {1, 1}, roots, [](const Vector& x) { return x; }),
                     std::invalid_argument);
}
TEST(ChargedDavidson, ChargedDavidsonRejectsComplexPair) {
    EXPECT_THROW(
        charged_davidson<EOMEACCSDResult>(
            {0, 0}, 1, [](const Vector& x) { return Vector{-x[1], x[0]}; }),
        std::runtime_error);
}
} // namespace
} // namespace ATV::cpu::scf::internal
