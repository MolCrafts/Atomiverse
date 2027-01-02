#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include <gtest/gtest.h>

namespace
{
using ATV::cuda::semiempirical::GFN1;

TEST(GFN1, ConstructorStartsColdWithoutAcceptedState)
{
    const GFN1 method;
    EXPECT_EQ(method.electronic_temperature(), 0);
    EXPECT_TRUE(method.last_occupations().empty());
    EXPECT_EQ(method.last_electron_count(), 0);
    EXPECT_EQ(method.last_entropy(), 0);
    EXPECT_TRUE(method.last_charges().empty());
    EXPECT_EQ(method.last_scc_iterations(), 0);
}

} // namespace
