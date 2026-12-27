#include "atomiverse/cuda/potentials/internal/harmonic_endpoint_work.cuh"
#include <algorithm>
#include <gtest/gtest.h>

using namespace ATV;

TEST(HarmonicEndpointWork, RunRefreshesCoordinatesAndCellForFixedTags) {
    cpu::Frame f(2);
    f.span(kAtom_tag)[0] = 42;
    f.span(kAtom_tag)[1] = 7;
    f.rebuild_tag_index(0, 2);
    f.add_bond(42, 7, 1);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_x)[1] = 9;
    const std::vector<cpu::task::BondHarmonicParams> a = {{{0, 2}, {0, 0}}},
                                                     b = {{{0, 3}, {0, 1}}};
    ATV::cuda::internal::HarmonicEndpointWork work;
    EXPECT_EQ(work.run(f, a, b), (std::array<double, 2>{2, 0}));
    auto xyz = work.staging();
    ASSERT_EQ(xyz.size(), 6u);
    std::fill(xyz.begin(), xyz.end(), 0);
    xyz[1] = 7;
    EXPECT_EQ(work.run(f, a, b, xyz), (std::array<double, 2>{18, 12}));
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_x)[1] = 10;
    EXPECT_EQ(work.run(f, a, b), (std::array<double, 2>{8, 3}));
}
