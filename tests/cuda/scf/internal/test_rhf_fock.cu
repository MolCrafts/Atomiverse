/// @file tests/cuda/scf/internal/test_rhf_fock.cu
/// @brief `cuda::scf::internal::RHFFockDevice::build` shape guards: both are
///        rejected before any device allocation.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "atomiverse/cuda/scf/internal/rhf_fock.cuh"

using namespace ATV;

TEST(RHFFockDevice, BuildRejectsDenseEriIndexOverflow) {
    // 216^4 exceeds INT_MAX. The current dense integral kernels use int
    // indices, so build must refuse the shape before any device allocation.
    constexpr int n = 216;
    std::vector<double> alpha(n, 1.0), coeff(n, 1.0);
    std::vector<int> angular_momentum(n, 0), atom(n, 0);
    cuda::scf::internal::RHFFockDevice fock{
        n,           n, 1, alpha.data(), coeff.data(), angular_momentum.data(),
        atom.data(), 1};
    cuda::Frame device_frame;
    device_frame.n_atoms_ = 1;
    cuda::scf::internal::EriPairOrder order;
    cuda::scf::SCFWorkspace workspace;
    EXPECT_THROW(fock.build({nullptr, device_frame, 0}, workspace, order),
                 std::invalid_argument);
    EXPECT_EQ(workspace.ERI, nullptr);
}

TEST(RHFFockDevice, BuildRejectsExcessOccupation) {
    const double alpha[] = {1.0, 1.0};
    const double coeff[] = {1.0, 1.0};
    const int angular_momentum[] = {0, 0};
    const int atom[] = {0, 0};
    cuda::scf::internal::RHFFockDevice fock{
        2, 2, 1, alpha, coeff, angular_momentum, atom, 3};
    cuda::Frame device_frame;
    device_frame.n_atoms_ = 1;
    cuda::scf::internal::EriPairOrder order;
    cuda::scf::SCFWorkspace workspace;
    EXPECT_THROW(fock.build({nullptr, device_frame, 0}, workspace, order),
                 std::invalid_argument);
    EXPECT_EQ(workspace.ERI, nullptr);
}

#endif // ATV_HAS_HF
