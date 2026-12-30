#include "atomiverse/cuda/frame/types.cuh"
#include "atomiverse/cuda/semiempirical/am1.cuh"
#include <gtest/gtest.h>
#include <stdexcept>
#include <type_traits>

namespace
{
using ATV::cuda::semiempirical::AM1;

TEST(AM1, ConstructorRejectsUnsupportedSpin)
{
    EXPECT_THROW(AM1(1, 3), std::invalid_argument);
    EXPECT_THROW(AM1(0, 0), std::invalid_argument);
    EXPECT_THROW(AM1(0, 34), std::invalid_argument);
    if constexpr (ATV::cuda::kPrecisionMode == ATV::cuda::PrecisionMode::Double &&
                  std::is_same_v<ATV::StorageReal, double>)
    {
        EXPECT_NO_THROW(AM1(0, 3));
        EXPECT_NO_THROW(AM1(0, 33));
    }
    else
    {
        EXPECT_THROW(AM1(0, 3), std::invalid_argument);
    }
}
} // namespace
