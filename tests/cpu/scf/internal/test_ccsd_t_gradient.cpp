#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"
#include "ccsd_density_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV::cpu::scf;
TEST(TriplesResponse, TriplesGivesFixedDensityAndSinglesSource)
{
    // PySCF 2.15.1 ccsd_t_rdm._t3_intermediates and ccsd_t_lambda.make_intermediates.
    // All-electron STO-3G water fixture with its ERI, C, diagonal Fock and T.
    // dvo and dovov include 1/2, dooov and dovvv omit the two equivalent
    // pair placements. The occupied Fock derivative carries a minus sign.
    const auto water = atv_test::Reference::load<atv_test::DensityWater>("ccsd_density_water");
    const auto right = water.cycle(water.full);
    internal::TriplesResponse r;
    static_cast<void>(right.triples(&r));
    EXPECT_NEAR(-r.fock(3, 3), 1.5088928349284079e-5, 1e-12);
    EXPECT_NEAR(r.fock(5, 5), 2.8872560993973312e-5, 1e-12);
    EXPECT_NEAR(.5 * r.fock(6, 2), .00016335573778667427, 1e-12);
    EXPECT_NEAR(.5 * r.integral(2, 6, 3, 5), -1.4163177491258661e-5, 1e-12);
    EXPECT_NEAR(.5 * r.integral(1, 5, 3, 3), -.00030808174907271123, 1e-12);
    EXPECT_NEAR(.5 * r.integral(2, 6, 5, 5), .0005530537168112176, 1e-12);
    EXPECT_NEAR(.5 * r.singles(3, 0) / right.eia(3, 0), -.0002891402738338244, 1e-12);
}
} // namespace
