#include "atomiverse/cpu/montecarlo/internal/closure_roots.h"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>

namespace {
using ATV::Vec3;
using ATV::cpu::mc::internal::closure_roots;

TEST(ClosureRoots, ClosureRootsSeparatesRepeatedProjectionsAtCircleSeams) {
    const Vec3 path[] = {{4, 4, 4}, {5, 4, 4}, {5, 5, 4.125}, {6, 5, 4},
                         {6, 6, 4}, {6, 6, 5}, {7, 6, 5},     {7, 7, 5}};
    auto roots = closure_roots(path, {5, 5, 3.875});
    ASSERT_TRUE(roots.resolved);
    ASSERT_EQ(roots.count, 10);
    // Projections (P3.x,P5.x) in complete_closure/pins.jsonl, local side 1.
    constexpr double pins[][2] = {{4.967266815236477, 6.018995474166786},
                                  {4.976425362189527, 6.055704765143684},
                                  {5.2655856194783, 6.136842315925748},
                                  {5.528113750863495, 6.452418793348456},
                                  {5.650343475450589, 6.575334286043856},
                                  {5.8108261755080255, 6.1222658836746655},
                                  {5.982964485620609, 6.990287739509938},
                                  {6, 6},
                                  {6, 7},
                                  {6.007661450995101, 6.009940611292452}};
    for (auto& pin : pins)
        EXPECT_EQ(std::count_if(
                      roots.points.begin(), roots.points.begin() + roots.count,
                      [&](const auto& r) {
                          return std::abs(r[0].x() - pin[0]) < 1e-9
                                 && std::abs(r[2].x() - pin[1]) < 1e-9;
                      }),
                  1);
}

TEST(ClosureRoots, ClosureRootsDistinguishesEmptyAndSingularParallelSets) {
    for (double x : {0., 1e-4}) {
        Vec3 path[] = {{0, 0, 0},         {1, 0, 0},         {1, 1, .125},
                       {1 + x, 1, 1.125}, {1 + x, 2, 1.125}, {1 + x, 2, 2.125}};
        auto roots = closure_roots(path, {1, 1, -.125});
        ASSERT_EQ(roots.resolved, x != 0);
        if (x != 0) {
            ASSERT_EQ(roots.count, 2);
            EXPECT_NEAR((roots.points[0][0] - roots.points[1][0]).norm(), 2 * x,
                        1e-12);
        }
    }
    Vec3 path[] = {{0, 0, 0},        {1, 0, 0},        {1, 1, .125},
                   {1.25, 2, 1.125}, {1.25, 2, 2.125}, {2.25, 2, 2.125}};
    auto roots = closure_roots(path, {1, 1, -.125});
    EXPECT_TRUE(roots.resolved);
    EXPECT_EQ(roots.count, 0);
}
} // namespace
