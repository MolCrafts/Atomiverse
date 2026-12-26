#include "atomiverse/cuda/scf/tdhf.cuh"
#include <gtest/gtest.h>

TEST(TDHF, RunRequiresConvergedReference) {
    using namespace ATV::cuda::scf;
    RHF mf;
    EXPECT_THROW(TDHF<RHF>{mf}.run(1), std::runtime_error);
}
