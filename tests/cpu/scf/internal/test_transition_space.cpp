#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/scf/internal/transition_space.h"

namespace ATV::cpu::scf::internal
{

TEST(TransitionSpace, ConstructorOrdersCoreTiesAndIncludesBothWindowEdges)
{
    const RealVector occ = {-1., -2., -2.};
    const RealVector virt = {0., 1.};
    const TransitionSpace core(occ, virt, 1);
    ASSERT_EQ(core.pairs().size(), 2u);
    EXPECT_EQ(core.pairs()[0].i, 1);
    EXPECT_EQ(core.pairs()[1].i, 1);
    EXPECT_EQ(core.pairs()[1].a, 1);
    const double ev = units::kHartreeInEv;
    const TransitionSpace window(occ, virt, ev, 2 * ev);
    ASSERT_EQ(window.pairs().size(), 4u);
    EXPECT_EQ(window.pairs()[0].gap, 1.);
    EXPECT_EQ(window.pairs()[2].i, 2);
    EXPECT_EQ(window.pairs()[3].a, 1);
    EXPECT_EQ(window.pairs()[3].i, 0);
    EXPECT_EQ(window.pairs()[3].gap, 2.);
    EXPECT_EQ(TransitionSpace(occ, virt, ev, ev).pairs().size(), 1u);
}

TEST(TransitionSpace, ConstructorAllowsEmptySpinOnlyByRequest)
{
    const RealVector occ = {-1.};
    const RealVector virt = {1.};
    const TransitionSpace empty(occ, virt, 0., 1., TransitionSpace::Empty::Allow);
    EXPECT_TRUE(empty.pairs().empty());
    EXPECT_THROW(TransitionSpace(occ, virt, 1., 0., TransitionSpace::Empty::Allow), std::invalid_argument);
}

TEST(TransitionSpace, ConstructorRejectsInvalidCountsAndWindows)
{
    const RealVector occ = {-1.};
    const RealVector virt = {1.};
    for (int count : {0, -1, 2})
        EXPECT_THROW(TransitionSpace(occ, virt, count), std::invalid_argument);
    EXPECT_THROW(TransitionSpace(occ, virt, 2., 1.), std::invalid_argument);
    EXPECT_THROW(TransitionSpace(occ, virt, 0., 1.), std::invalid_argument);
    EXPECT_THROW(TransitionSpace(occ, virt, 0., std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_THROW(TransitionSpace(occ, virt, std::numeric_limits<double>::quiet_NaN(), 3.), std::invalid_argument);
}

} // namespace ATV::cpu::scf::internal
