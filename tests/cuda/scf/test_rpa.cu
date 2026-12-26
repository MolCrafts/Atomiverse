#include "atomiverse/cuda/scf/rpa.cuh"
#include <gtest/gtest.h>

TEST(DirectRPA, RunRequiresConvergedReference) {
    using namespace ATV::cuda::scf;
    RHF hf;
    EXPECT_THROW(DirectRPA<RHF>{hf}.run(), std::runtime_error);
}
