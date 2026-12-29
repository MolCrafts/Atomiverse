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

namespace
{

/// The two-electron gradient of four p functions, one component of each, on
/// four atoms. With both spin densities at half the total, the unrestricted
/// kernel must give the restricted gradient.
void expect_cpu_gradient(const std::array<int, 4>& component, bool unrestricted)
{
    SCOPED_TRACE(testing::Message() << "components " << testing::PrintToString(component)
                                    << (unrestricted ? ", UHF" : ", RHF"));
    PrimitiveQuartet input(15);
    const int n = input.n;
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
    double* d_half = input.copy(density);
    double* d_force = nullptr;
    input.allocate(d_force, 12);
    std::array<double, 12> even_force{};
    for (int sign : {1, -1})
    {
        std::vector<double> signed_density(density);
        for (double& value : signed_density)
            value *= sign;
        ATV_CUDA_CHECK(
            cudaMemcpy(d_P, signed_density.data(), signed_density.size() * sizeof(double), cudaMemcpyHostToDevice));
        for (double& value : signed_density)
            value *= 0.5;
        ATV_CUDA_CHECK(
            cudaMemcpy(d_half, signed_density.data(), signed_density.size() * sizeof(double), cudaMemcpyHostToDevice));
        // Pageable copies: on the device before the kernels start on their own stream.
        ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
        if (unrestricted)
        {
            cuda::scf::launch_uhf_forces_sp(d_force, d_force + 4, d_force + 8, d_P, d_W, d_half, d_half, input.d_alpha,
                                            input.d_coefficient, input.d_center, d_atom, input.d_angular,
                                            input.d_ao_shell, input.d_ao_cart, d_charge, input.d_center, n, 1, 4,
                                            input.stream);
        }
        else
        {
            cuda::scf::launch_rhf_forces_sp(
                d_force, d_force + 4, d_force + 8, d_P, d_W, input.d_alpha, input.d_coefficient, input.d_center, d_atom,
                input.d_angular, input.d_ao_shell, input.d_ao_cart, d_charge, input.d_center, n, 1, 4, input.stream);
        }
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

} // namespace

// Unlike components fill the largest Hermite box, equal ones raise one axis
// to order five.
TEST(DeviceForces, LaunchRhfForcesSpMatchesCpuAtHermiteOrderFive)
{
    for (const auto& component : {std::array{0, 1, 2, 0}, std::array{0, 0, 0, 0}, std::array{1, 1, 2, 2}})
        expect_cpu_gradient(component, false);
}

TEST(DeviceForces, LaunchUhfForcesSpMatchesCpuForEqualSpinDensities) { expect_cpu_gradient({0, 1, 2, 0}, true); }
