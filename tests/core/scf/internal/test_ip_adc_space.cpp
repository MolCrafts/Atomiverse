#include "atomiverse/core/scf/internal/ip_adc_space.h"
#include <gtest/gtest.h>

using ATV::scf::internal::IpAdcSpace;

TEST(IpAdcSpace, ConstructorRejectsInvalidAndOverflowingDimensions)
{
    for (int c : {-1, 0, 4})
        EXPECT_THROW(IpAdcSpace(3, 2, c), std::invalid_argument);
    EXPECT_THROW(IpAdcSpace(3, 0, 1), std::invalid_argument);
    EXPECT_THROW(IpAdcSpace(50000, 1, 50000), std::overflow_error);
    EXPECT_THROW(IpAdcSpace(2, std::numeric_limits<int>::max(), 1), std::overflow_error);
}

TEST(IpAdcSpace, IndexRoundTripsBothHoleOrdersAndFullSpace)
{
    for (int c : {1, 2, 3})
    {
        IpAdcSpace space(3, 2, c);
        int row = c;
        for (int a = 0; a < 2; ++a)
        {
            for (int j = 0; j < 3; ++j)
            {
                for (int k = 0; k < 3; ++k)
                {
                    if (j >= c && k >= c)
                        continue;
                    EXPECT_EQ(space.index(a, j, k), row++);
                    const auto d = space.unpack(space.index(a, k, j));
                    EXPECT_EQ(d.a, a);
                    EXPECT_EQ(d.j, k);
                    EXPECT_EQ(d.k, j);
                }
            }
        }
        EXPECT_EQ(row, space.dimension());
    }
}

TEST(IpAdcSpace, EligibleRootExcludesNegativeSpectrumThroughCutoff)
{
    for (double energy : {-0.25, -1e-6})
        EXPECT_FALSE(IpAdcSpace::eligible_root(energy));
    for (double energy : {-1e-7, 0., 0.5})
        EXPECT_TRUE(IpAdcSpace::eligible_root(energy));
}
