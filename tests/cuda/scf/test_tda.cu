#include "atomiverse/cuda/scf/tda.cuh"
#include <gtest/gtest.h>

TEST(TDA, RunRequiresConvergedReference)
{
    using namespace ATV::cuda::scf;
    RHF mf;
    EXPECT_THROW(static_cast<void>(TDA<RHF>{mf}.solve(1)), std::runtime_error);
}
