#include "atomiverse/cpu/potentials/angle_cosine_buck6d.h"
#include <gtest/gtest.h>

namespace
{
using Bend = ATV::cpu::AngleCosineBuck6D;

TEST(AngleCosineBuck6D, ConstructorRejectsInvalidTables)
{
    const Bend::TypePairs rows{{{0, 0}, {1, 2, 3, 4, 5}}};
    EXPECT_THROW(Bend({}, {}, {}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {0}, {0}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {}, rows), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, rows, -0.1), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, {}), std::invalid_argument);
    EXPECT_THROW(Bend({1}, {1}, {0}, {{{1, 0}, {1, 2, 3, 4, 5}}}), std::invalid_argument);
}

TEST(AngleCosineBuck6D, NeighborCutoffIncludesEveryType)
{
    const Bend angle({1}, {1}, {0}, {{{0, 0}, {1, 2, 3, 4, 5}}, {{1, 0}, {1, 2, 3, 4, 7}}, {{1, 1}, {1, 2, 3, 4, 6}}});
    EXPECT_EQ(angle.neighbor_cutoff(), 7);
}
} // namespace
