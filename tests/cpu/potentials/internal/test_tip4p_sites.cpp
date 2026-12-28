#include "atomiverse/cpu/potentials/internal/tip4p_sites.h"
#include <gtest/gtest.h>
using namespace ATV;

TEST(Tip4pSites, RefreshUsesClosestImagesAndUpdatesWithoutRebuilding)
{
    cpu::Frame f(3);
    f.box = cpu::Box(Mat3::diagonal(10, 10, 10));
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = i ? 2 : 1;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 0;
    }
    f.rebuild_tag_index(0, 3);
    auto x = f.span(kAtom_x);
    x[0] = 9.5;
    x[1] = 0.5;
    x[2] = 9;
    cpu::internal::Tip4pSites sites;
    sites.prepare(3);
    cpu::md::PairList pairs;
    sites.refresh(f, 3, 1, 2, .5, &pairs);
    EXPECT_DOUBLE_EQ(sites.mx_[0], 9.625);
    x[1] = 1;
    sites.refresh(f, 3, 1, 2, .5, &pairs);
    EXPECT_DOUBLE_EQ(sites.mx_[0], 9.75);
    EXPECT_DOUBLE_EQ(sites.mx_[1], 1);
}
TEST(Tip4pSites, ScatterAddsTheTransposeToAtomicForces)
{
    cpu::Frame f(3);
    cpu::internal::Tip4pSites sites;
    sites.prepare(3);
    sites.is_O_ = {1, 0, 0};
    sites.h1_ = {2};
    sites.h2_ = {1};
    sites.clear_forces(3);
    sites.fx = {8, 1, -2};
    for (int i = 0; i < 3; ++i)
    {
        f.span(kAtom_fx)[i] = 3;
        f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;
    }
    sites.scatter(f, 3, .25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], 9);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 5);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[2], 2);
}
