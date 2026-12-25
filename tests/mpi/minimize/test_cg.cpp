/// @file tests/mpi/minimize/test_cg.cpp
/// @brief Multi-rank tests of `cpu::minimizer::CG`: one bad rank fails every
///        rank. Runs at N=2 and N=4.

#include <gtest/gtest.h>

#include "atomiverse/cpu/minimize/cg.h"
#include "mpi/minimize/rank_collective_helpers.h"

using namespace ATV;

TEST(CG, LaunchFailsEveryRankOnOneRanksNonfiniteForce) {
    atv_test::minimize::expect_one_bad_force_fails_every_rank<
        cpu::minimizer::CG>();
}

TEST(CG, LaunchUsesGlobalFletcherReevesNormRatio) {
    atv_test::minimize::WorldContext w;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(10);
    cpu::minimizer::CG cg(1, minimizer::CGFormula::FletcherReeves);
    cg.line_search(cpu::minimizer::LineSearchMode::Fixed);
    cg.build({w.context, f});
    // Each pair contributes 1² + 2² then 2² + 1², so global β = 1.
    const double first = 1 + w.context.mpi_rank % 2;
    for (double force : {first, 3 - first}) {
        f.span(kAtom_fx)[0] = force;
        for (auto phase : {minimizer::Phase::search_direction,
                           minimizer::Phase::line_search})
            cg.launch({w.context, f, slot_of(phase), 0});
    }
    EXPECT_EQ(f.span(kAtom_x)[0], first + 3);
}
