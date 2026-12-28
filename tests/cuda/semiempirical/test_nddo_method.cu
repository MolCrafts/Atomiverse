/// @file tests/cuda/semiempirical/test_nddo_method.cu
/// @brief `cuda::semiempirical::NddoMethod`: the shared constructor guards.
#include "atomiverse/cuda/semiempirical/mndo_solver.cuh"
#include "atomiverse/cuda/semiempirical/pm3_solver.cuh"
#include "atomiverse/cuda/semiempirical/rm1_solver.cuh"
#include <gtest/gtest.h>
#include <stdexcept>

namespace {
using namespace ATV::cuda::semiempirical;

template <class Method>
void expect_closed_shell_only() {
    EXPECT_NO_THROW(Method());
    EXPECT_THROW(Method(1), std::invalid_argument);
    EXPECT_THROW(Method(0, 2), std::invalid_argument);
    EXPECT_THROW(Method(0, 1, 0), std::invalid_argument);
}

TEST(NddoMethod, ConstructorRejectsChargeAndOpenShell) {
    expect_closed_shell_only<RM1>();
    expect_closed_shell_only<MNDO>();
    expect_closed_shell_only<PM3>();
}
} // namespace
