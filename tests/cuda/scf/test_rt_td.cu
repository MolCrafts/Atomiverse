#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rt_td.cuh"
#include <gtest/gtest.h>
#include <limits>
namespace {
using namespace ATV::cuda::scf;
TEST(RTTDHF, ConstructorRejectsInvalidControls) {
    RHF hf;
    EXPECT_THROW(RTTDHF(hf, 0, 2, {}), std::invalid_argument);
    EXPECT_THROW(RTTDHF(hf, .1, -1, {}), std::invalid_argument);
    EXPECT_THROW(RTTDHF(hf, .1, 2, {}, false, 0), std::invalid_argument);
    EXPECT_THROW(
        RTTDHF(hf, .1, 2, {0, 0, std::numeric_limits<double>::infinity()}),
        std::invalid_argument);
}
} // namespace
