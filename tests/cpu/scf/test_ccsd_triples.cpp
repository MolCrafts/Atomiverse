#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

#include "atomiverse/cpu/scf/internal/ccsd_t_gradient.h"
#include "cpu/scf/internal/ccsd_density_helpers.h"
#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/scf/internal/integrals.h"

namespace
{
using namespace ATV::cpu::scf;

TEST(CcsdSpatialCycle, TriplesWeightsDistinctAndRepeatedVirtualIndices)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({6, 6, 6, 6});
    SlaterDeterminant det(xt::eye<double>(6), {-1, -1, -1, 1, 1, 1}, {1, 1, 1, 0, 0, 0}, 3);
    CcsdSpatialCycle cycle(ints.view(), det, 0., 0);
    // Isolate W_012. With distinct virtuals its projector coefficient
    // is 4 and D=-6. Repeating b=c adds W_021 with exchange weight -2
    // and halves the virtual multiplicity.
    cycle.eri(0, 3, 5, 4) = 1.;
    cycle.t2(2, 1, 2, 2) = 1.;
    internal::TriplesResponse response;
    EXPECT_NEAR(cycle.triples(), -4. / 3., 1e-14);
    EXPECT_NEAR(cycle.triples(&response), -4. / 3., 1e-14);
    // The isolated term is quadratic in both factors of W.
    EXPECT_NEAR(response.doubles(2, 1, 2, 2), -8. / 3., 1e-14);
    EXPECT_NEAR(response.integral(0, 3, 5, 4), -8. / 3., 1e-14);
    cycle.t2.fill(0.);
    cycle.t2(2, 1, 1, 2) = 1.;
    EXPECT_NEAR(cycle.triples(), -2. / 3., 1e-14);
    EXPECT_NEAR(cycle.triples(&response), -2. / 3., 1e-14);
    EXPECT_NEAR(response.doubles(2, 1, 1, 2), -4. / 3., 1e-14);
}

TEST(CcsdSpatialCycle, TriplesGivesFixedDensityAndSinglesSource)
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

TEST(CcsdSpatialCycle, TriplesVanishesForOneActivePair)
{
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({4, 4, 4, 4});
    SlaterDeterminant det(xt::eye<double>(4), {-3, -1, 1, 2}, {1, 1, 0, 0}, 2);
    CcsdSpatialCycle cycle(ints.view(), det, 0., 0, false, 1);
    EXPECT_DOUBLE_EQ(cycle.triples(), 0.);
}
} // namespace
