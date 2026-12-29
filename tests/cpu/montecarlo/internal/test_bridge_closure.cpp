#include "atomiverse/cpu/montecarlo/internal/bridge_closure.h"
#include <gtest/gtest.h>
#include <numbers>

using namespace ATV;
using cpu::mc::internal::Bridge;
using cpu::mc::internal::bridge_closure;

namespace
{
// Axial unit links with right angles. P=(x,+/-y,0), Q=(d-x,+/-t,+/-z),
// x=(d^2-1)/(2d), t=(1-x(d-x))/y and D=d^2 y^2 z.
const Bridge straight{{0, 0, 1},
                      {5. / 12, .909059342886309, 0},
                      {13. / 12, .60349317721024, -.679841800678349},
                      {1.5, 0, 0},
                      {3.5, 0, 1}};
} // namespace

TEST(BridgeClosure, BridgeClosureFindsAllSignedBranches)
{
    auto solutions = bridge_closure(straight, {1.2, 0, 0}, {3.2, 0, 1});
    ASSERT_EQ(solutions.count, 4);
    int signs = 0;
    for (const auto& root : solutions.roots)
    {
        EXPECT_NEAR(root.p.x(), 11. / 60, 1e-13);
        EXPECT_NEAR(std::abs(root.p.y()), .9830508068705752, 1e-13);
        EXPECT_NEAR(root.p.z(), 0, 1e-13);
        EXPECT_NEAR(root.q.x(), 61. / 60, 1e-13);
        EXPECT_NEAR(std::abs(root.q.y()), .827638923059475, 1e-13);
        EXPECT_NEAR(std::abs(root.q.z()), .5304740351099575, 1e-13);
        EXPECT_GT(root.q.y() * root.p.y(), 0);
        EXPECT_NEAR(root.determinant(), .738207667259017, 1e-13);
        signs |= 1 << ((root.p.y() > 0 ? 2 : 0) + (root.q.z() > 0 ? 1 : 0));
    }
    EXPECT_EQ(signs, 15);
}
TEST(BridgeClosure, BridgeClosureRejectsCollinearTangentAndInfeasibleCenters)
{
    for (const auto& r : {Vec3{0, 0, 2}, Vec3{1 + std::numbers::sqrt2, 0, 0}, Vec3{3, 0, 0}})
        EXPECT_EQ(bridge_closure(straight, r, r + Vec3::unit_z()).count, 0);
}
