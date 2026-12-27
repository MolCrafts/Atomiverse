#include "atomiverse/cpu/potentials/internal/harmonic_endpoint_work.h"
#include <gtest/gtest.h>

using namespace ATV;

TEST(HarmonicEndpointWork, RunSharesWrappedDistanceAcrossUnequalSpringTables) {
    cpu::Frame frame(2);
    frame.span(kAtom_tag)[0] = 42;
    frame.span(kAtom_tag)[1] = 7;
    frame.rebuild_tag_index(0, 2);
    frame.add_bond(42, 7, 1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[1] = 9;
    const std::vector<cpu::task::BondHarmonicParams> a = {{{0, 2}, {0, 0}},
                                                          {{0, 4}, {0, 0.5}}},
                                                     b = {{{0, 3}, {0, 1}}};
    cpu::internal::HarmonicEndpointWork work;
    EXPECT_EQ(work.run(frame, a, b), (std::array<double, 2>{3, 0}));
    frame.box = cpu::Box::cubic(12);
    frame.span(kAtom_x)[1] = 10;
    EXPECT_EQ(work.run(frame, a, b), (std::array<double, 2>{17, 3}));
}
