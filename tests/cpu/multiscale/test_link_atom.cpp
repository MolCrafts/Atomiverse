/// @file tests/cpu/multiscale/test_link_atom.cpp
/// @brief Unit tests of the free functions of cpu/multiscale/link_atom.h:
///        H link-atom placement and link-force projection. (Deriving link
///        cuts from bond topology is QmSubsystem::build, tested in
///        internal/test_qm_subsystem.cpp.)
#include <gtest/gtest.h>

#include "atomiverse/cpu/multiscale/link_atom.h"

using namespace ATV;

TEST(LinkAtom, PlaceLinkHydrogenFollowsPlacementFormula)
{
    double hx = 0;
    double hy = 0;
    double hz = 0;
    cpu::place_link_hydrogen(0, 0, 0, 2, 0, 0, 0.5, hx, hy, hz);
    EXPECT_NEAR(hx, 1.0, 1e-14);
    EXPECT_NEAR(hy, 0.0, 1e-14);
    EXPECT_NEAR(hz, 0.0, 1e-14);
    cpu::place_link_hydrogen(1, 2, 3, 4, 2, 3, 0.709, hx, hy, hz);
    EXPECT_NEAR(hx, 1.0 + 0.709 * 3.0, 1e-12);
    EXPECT_NEAR(hy, 2.0, 1e-12);
    EXPECT_NEAR(hz, 3.0, 1e-12);
}

TEST(LinkAtom, ProjectLinkForcePartitionsForceBetweenQmAndMm)
{
    double fqx = 0;
    double fqy = 0;
    double fqz = 0;
    double fmx = 0;
    double fmy = 0;
    double fmz = 0;
    const double g = 0.7;
    const double fhx = 10.0;
    const double fhy = -4.0;
    const double fhz = 2.0;
    cpu::project_link_force(g, fhx, fhy, fhz, fqx, fqy, fqz, fmx, fmy, fmz);
    EXPECT_NEAR(fqx, (1.0 - g) * fhx, 1e-14);
    EXPECT_NEAR(fqy, (1.0 - g) * fhy, 1e-14);
    EXPECT_NEAR(fqz, (1.0 - g) * fhz, 1e-14);
    EXPECT_NEAR(fmx, g * fhx, 1e-14);
    EXPECT_NEAR(fmy, g * fhy, 1e-14);
    EXPECT_NEAR(fmz, g * fhz, 1e-14);
    EXPECT_NEAR(fqx + fmx, fhx, 1e-14);
    EXPECT_NEAR(fqy + fmy, fhy, 1e-14);
    EXPECT_NEAR(fqz + fmz, fhz, 1e-14);
}
