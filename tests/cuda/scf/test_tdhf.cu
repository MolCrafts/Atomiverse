#include "atomiverse/cuda/scf/tdhf.cuh"
#include <gtest/gtest.h>

namespace ATV::cuda::scf
{
TEST(TDA, RunRejectsMissingStandaloneReference)
{
    UHF mf(cpu::scf::BasisSet::STO3G, 1, 0);
    EXPECT_THROW(TDA<UHF>{mf}.solve(1), std::runtime_error);
}
} // namespace ATV::cuda::scf

#ifndef ATV_GPU_HIP
TEST(TDHF, RunRequiresConvergedReference)
{
    using namespace ATV::cuda::scf;
    RHF mf;
    EXPECT_THROW(static_cast<void>(TDHF<RHF>{mf}.solve(1)), std::runtime_error);
}
#endif
