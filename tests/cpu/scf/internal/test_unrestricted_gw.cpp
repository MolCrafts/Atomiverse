#include "atomiverse/cpu/scf/internal/unrestricted_gw.h"

#include <gtest/gtest.h>

#include <xtensor-blas/xlinalg.hpp>

#include "../ubse_reference.h"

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

TEST(UnrestrictedGW, UnrestrictedGwCouplesBothSpinBlocks)
{
    const auto gw = four_hydrogen_gw();
    // Frobenius norm of the concatenated L_ov Gram matrix, and gw.mo_energy.
    const RealMatrix gram = xt::linalg::dot(xt::transpose(gw.ov), gw.ov);
    EXPECT_NEAR(xt::linalg::norm(gram), 0.4150518758660538, 1e-9);
    EXPECT_NEAR(gw.qp(0, 1), -0.7664830781640215, 1e-7);
    EXPECT_NEAR(gw.qp(1, 1), -0.4778558507659771, 1e-7);
}
} // namespace ATV::cpu::scf::internal
