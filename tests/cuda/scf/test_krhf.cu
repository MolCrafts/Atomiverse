#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/scf/krhf.cuh"
#include <gtest/gtest.h>

TEST(KRHF, RunNestedErasedRejectsSmearingBeforeGeometryTransfer) {
    ATV::cuda::scf::KRHF method{
        ATV::cpu::scf::BasisSet::STO3G, {1, 1, 2}, 0, 1e-12, 40, 0.1};
    ATV::cuda::Context context{};
    ATV::cuda::Frame frame{};
    EXPECT_THROW(method.run_nested_erased(context, frame, 1),
                 std::invalid_argument);
}
