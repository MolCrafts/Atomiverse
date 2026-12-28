#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

#include <gtest/gtest.h>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/cpu/scf/internal/integrals.h"

namespace {
using namespace ATV::cpu::scf;

TEST(CcsdSpatialCycle, TriplesWeightsDistinctAndRepeatedVirtualIndices) {
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({6, 6, 6, 6});
    SlaterDeterminant det(xt::eye<double>(6), {-1, -1, -1, 1, 1, 1},
                          {1, 1, 1, 0, 0, 0}, 3);
    CcsdSpatialCycle cycle(ints.view(), det, 0., false);
    // Isolate W_012. With distinct virtuals its projector coefficient
    // is 4 and D=-6. Repeating b=c adds W_021 with exchange weight -2
    // and halves the virtual multiplicity.
    cycle.eri(0, 3, 5, 4) = 1.;
    cycle.t2(2, 1, 2, 2) = 1.;
    EXPECT_NEAR(cycle.triples(), -4. / 3., 1e-14);
    cycle.t2.fill(0.);
    cycle.t2(2, 1, 1, 2) = 1.;
    EXPECT_NEAR(cycle.triples(), -2. / 3., 1e-14);
}

TEST(CcsdSpatialCycle, TriplesVanishesForOneActivePair) {
    internal::IntegralWorkspace ints;
    ints.ERI = xt::zeros<double>({4, 4, 4, 4});
    SlaterDeterminant det(xt::eye<double>(4), {-3, -1, 1, 2}, {1, 1, 0, 0}, 2);
    CcsdSpatialCycle cycle(ints.view(), det, 0., false, false, 1);
    EXPECT_DOUBLE_EQ(cycle.triples(), 0.);
}
} // namespace
