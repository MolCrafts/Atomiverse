#include "atomiverse/core/rhf_reflection.h"
#include "atomiverse/cuda/device/compat/cuda_runtime.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"

#include <gtest/gtest.h>
#include <vector>

namespace
{
__global__ void project(int n, int d, const double* pos, const int* z, double* force)
{
    ATV::scf::internal::project_rhf_reflection(
        n, d, [=](int i) { return pos + 3 * i; }, [=](int i) { return z[i]; },
        [=](int i) -> double& { return force[i]; });
}

/// Water with a hydrogen first, so that the mirror plane y = 0 does not hold
/// the first nucleus. Returns the y forces after the projection.
std::vector<double> projected(double last_y)
{
    const std::vector<double> pos{1, -2, 2, 1, 0, 1, 1, last_y, 2};
    const std::vector<int> z{1, 8, 1};
    const std::vector<double> force{2e-14, 1e-14, -2e-14};
    thrust::device_vector<double> d_pos(pos);
    thrust::device_vector<int> d_z(z);
    thrust::device_vector<double> d_force(force);
    project<<<1, 1>>>(3, 1, d_pos.data().get(), d_z.data().get(), d_force.data().get());
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<double> result(3);
    thrust::copy(d_force.begin(), d_force.end(), result.begin());
    return result;
}

TEST(RhfReflection, ProjectRhfReflectionFindsAPlaneOffTheFirstNucleus)
{
    EXPECT_EQ(projected(2), (std::vector<double>{2e-14, 0., -2e-14}));
}

TEST(RhfReflection, ProjectRhfReflectionKeepsForcesWithoutAMirrorImage)
{
    EXPECT_EQ(projected(3), (std::vector<double>{2e-14, 1e-14, -2e-14}));
}
} // namespace
