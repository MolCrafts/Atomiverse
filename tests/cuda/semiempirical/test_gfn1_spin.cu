#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include <gtest/gtest.h>
#include <limits>

namespace
{
using ATV::cuda::semiempirical::GFN1;

TEST(GFN1, ConstructorChecksMultiplicity)
{
    EXPECT_THROW(GFN1(0, 3), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 0), std::invalid_argument);
    const GFN1 ion(1, 1, 300);
    EXPECT_EQ(ion.charge(), 1);
    EXPECT_EQ(ion.multiplicity(), 1);
    EXPECT_EQ(ion.electronic_temperature(), 300);
}

TEST(GFN1, ConstructorRejectsInvalidElectronicTemperature)
{
    EXPECT_THROW(GFN1(0, 1, -1), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 1, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(GFN1(0, 1, std::numeric_limits<double>::infinity()), std::invalid_argument);
}
} // namespace
