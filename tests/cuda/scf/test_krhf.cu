#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/scf/krhf.cuh"
#include <gtest/gtest.h>

TEST(KRHF, RunNestedErasedRejectsSmearingBeforeGeometryTransfer)
{
    ATV::cuda::scf::KRHF method{ATV::cpu::scf::BasisSet::STO3G, 0, 1e-12, 40, 0.1};
    method.set_k_points({.mesh = {1, 1, 2}, .gamma_centered = true, .time_reversal = false});
    ATV::cuda::Context context{};
    ATV::cuda::Frame frame{};
    EXPECT_THROW(method.run_nested_erased(context, frame, 1), std::invalid_argument);
}

TEST(KRHF, SetKPointsRefusesAFoldedMesh)
{
    ATV::cuda::scf::KRHF method{ATV::cpu::scf::BasisSet::STO3G};
    const ATV::electronic::MonkhorstPack mesh{{2, 1, 1}, true, false};
    method.set_k_points(mesh);
    EXPECT_THROW(method.set_k_points({.mesh = {3, 1, 1}}), std::invalid_argument);
    EXPECT_EQ(method.k_points(), mesh);
}
