/// @file tests/cuda/scf/test_device_forces.cu
/// @brief GPU force kernels against the CPU derivative integrals.

#include <array>
#include <gtest/gtest.h>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/device_forces.cuh"
#include "primitive_quartet_helpers.h"

using namespace ATV;
using atv_test::scf::PrimitiveQuartet;

TEST(DeviceForces, LaunchRhfForcesSpMatchesCpuAtHermiteOrderFive)
{
    PrimitiveQuartet input(15);
    const int n = input.n;
    const int component[4] = {0, 1, 2, 0};
    const double weight[4] = {0.7, -0.4, 0.9, 0.3};
    std::vector<double> density(n * n, 0);
    std::vector<double> zero(n * n, 0);
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
            density[input.start[i] + component[i] + n * (input.start[j] + component[j])] = weight[i] * weight[j];
    }
    const std::array<int, 4> atom{0, 1, 2, 3};
    const std::array<int, 4> nuclear_charge{};
    int* d_atom = input.copy(atom);
    int* d_charge = input.copy(nuclear_charge);
    double* d_W = input.copy(zero);
    double* d_P = input.copy(density);
    double* d_force = nullptr;
    input.allocate(d_force, 12);
    std::array<double, 12> even_force{};
    for (int sign : {1, -1})
    {
        std::vector<double> signed_density(density);
        for (double& value : signed_density)
            value *= sign;
        ATV_CUDA_CHECK(cudaMemcpyAsync(d_P, signed_density.data(), signed_density.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, input.stream));
        cuda::scf::launch_rhf_forces_sp(d_force, d_force + 4, d_force + 8, d_P, d_W, input.d_alpha, input.d_coefficient,
                                        input.d_center, d_atom, input.d_angular, input.d_ao_shell, input.d_ao_cart,
                                        d_charge, input.d_center, n, 1, 4, input.stream);
        ATV_CUDA_CHECK(cudaGetLastError());
        std::array<double, 12> got;
        ATV_CUDA_CHECK(cudaMemcpyAsync(got.data(), d_force, sizeof(got), cudaMemcpyDeviceToHost, input.stream));
        ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
        // The 1e contribution is odd in P; averaging +/-P isolates the
        // even 2e gradient without adding a special production launcher.
        for (int a = 0; a < 4; ++a)
        {
            for (int axis = 0; axis < 3; ++axis)
                even_force[a * 3 + axis] += 0.5 * got[a + axis * 4];
        }
    }
    std::array<double, 12> gradient{};
    for (int i = 0; i < 4; ++i)
    {
        for (int j = 0; j < 4; ++j)
        {
            for (int k = 0; k < 4; ++k)
            {
                for (int l = 0; l < 4; ++l)
                {
                    const int shell[4] = {i, j, k, l};
                    const auto a = input.block(i);
                    const auto b = input.block(j);
                    const auto c = input.block(k);
                    const auto d = input.block(l);
                    const int index = ((component[i] * 3 + component[j]) * 3 + component[k]) * 3 + component[l];
                    const double factor = 0.25 * weight[i] * weight[j] * weight[k] * weight[l];
                    for (int which = 0; which < 4; ++which)
                    {
                        std::array<double, 3 * 81> derivative{};
                        cpu::scf::native::rys_eri_block_deriv(a, b, c, d, which, derivative.data());
                        for (int axis = 0; axis < 3; ++axis)
                            gradient[shell[which] * 3 + axis] += factor * derivative[axis * 81 + index];
                    }
                }
            }
        }
    }
    for (int a = 0; a < 4; ++a)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(even_force[a * 3 + axis],
                        -gradient[a * 3 + axis] * units::kHartreeInEv * units::kAngstromInBohr, 2e-11)
                << "raised p quartet atom=" << a << " axis=" << axis;
        }
    }
}
