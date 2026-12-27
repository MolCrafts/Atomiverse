#include "atomiverse/cuda/longrange/internal/charge_mesh.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV::cuda;
__global__ void deposit(unsigned long long* sites, ForceFault* errors) {
    const int i = threadIdx.x;
    auto* site = sites + i;
    auto* fault = errors + i;
    // A small charge would be lost between these two large floating deposits.
    if (i < 2) {
        internal::add_to_mesh(site, 0x1p18, fault, i);
        internal::add_to_mesh(site, i ? -0x1p18 : 0x1p-44, fault, i);
        internal::add_to_mesh(site, i ? 0x1p-44 : -0x1p18, fault, i);
    } else if (i == 2) {
        internal::add_to_mesh(site, 0x1p18, fault, i);
        internal::add_to_mesh(site, 0x1p18, fault, i);
    } else {
        internal::add_to_mesh(site, i == 3 ? 0x1p19 : NAN, fault, i);
    }
}

TEST(ChargeMesh, AddToMeshPreservesTicksAndReportsOverflow) {
    unsigned long long *sites, values[5]{};
    ForceFault *faults, errors[5]{};
    ASSERT_EQ(cudaSuccess, cudaMalloc(&sites, sizeof(values)));
    ASSERT_EQ(cudaSuccess, cudaMalloc(&faults, sizeof(errors)));
    ASSERT_EQ(cudaSuccess, cudaMemset(sites, 0, sizeof(values)));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(faults, errors, sizeof(errors),
                                      cudaMemcpyHostToDevice));
    deposit<<<1, 5>>>(sites, faults);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(values, sites, sizeof(values),
                                      cudaMemcpyDeviceToHost));
    ASSERT_EQ(cudaSuccess, cudaMemcpy(errors, faults, sizeof(errors),
                                      cudaMemcpyDeviceToHost));
    cudaFree(sites);
    cudaFree(faults);
    for (int i = 0; i < 5; ++i) {
        EXPECT_EQ(errors[i].kinds, i < 2 ? 0u : ForceFault::kAccumulation);
        if (i < 2)
            EXPECT_EQ(values[i], 1ULL);
        else
            EXPECT_EQ(errors[i].row, i);
    }
}
} // namespace
