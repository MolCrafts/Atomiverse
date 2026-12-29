#include "atomiverse/cpu/scf/internal/unrestricted_gw.h"

#include <gtest/gtest.h>

namespace ATV::cpu::scf::internal
{
TEST(UnrestrictedGW, BroadenedQuasiparticleFollowsLocalRoot)
{
    // Single pole at zero. For center = 0.01 Ha, w = 0.02 Ha
    // solves w - center = g*w/(w^2 + (3*0.005)^2) with g = 0.0003125 Ha^2.
    const RealMatrix poles = {{0.}};
    const RealMatrix weights = {{0.0003125}};
    EXPECT_NEAR(broadened_quasiparticle(0.01, poles, weights), 0.02, 1e-12);
}

TEST(UnrestrictedGW, BroadenedQuasiparticleRejectsMismatchedWeights)
{
    const RealMatrix poles = {{0., 1.}};
    const RealMatrix weights = {{0.1}};
    EXPECT_THROW((void)broadened_quasiparticle(0., poles, weights), std::invalid_argument);
}
} // namespace ATV::cpu::scf::internal
