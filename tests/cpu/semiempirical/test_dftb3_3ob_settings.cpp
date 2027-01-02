#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/dftb3.h"

using namespace ATV::cpu::semiempirical;

TEST(DFTB3, ConstructorDistinguishesChargeFromExplicitZeroKelvin)
{
    const DFTB3 neutral{DftbSkSet::ThreeOb, 0};
    EXPECT_FALSE(neutral.hubbard_du_ha());
    for (const auto boundary : {DftbBoundary::cluster, DftbBoundary::lattice})
    {
        const DFTB3 uncharged{DftbSkSet::ThreeOb, boundary, 0};
        EXPECT_FALSE(uncharged.hubbard_du_ha());
    }
    const DFTB3 cold{DftbSkSet::ThreeOb, 0.};
    const DFTB3 explicit_cluster{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0.};
    EXPECT_EQ(cold.hubbard_du_ha(), basis_data::k3obHubbardDerivsHa);
    EXPECT_EQ(explicit_cluster.hubbard_du_ha(), cold.hubbard_du_ha());
}

TEST(DFTB3, ConstructorValidatesTemperatureWithEitherBoundaryOverload)
{
    for (double invalid : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, invalid), std::invalid_argument);
        EXPECT_THROW(DFTB3(DftbSkSet::ThreeOb, DftbBoundary::cluster, invalid), std::invalid_argument);
    }
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, 0.), std::invalid_argument);
    EXPECT_THROW(DFTB3(DftbSkSet::MioSketch, DftbBoundary::lattice, 0.), std::invalid_argument);
}
