/// @file tests/cuda/scf/primitive_quartet_helpers.h
/// @brief Shell data on the device shared by the tests of the s and p integral
///        and force kernels.
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include "atomiverse/cpu/scf/native_integrals.h"
#include "atomiverse/cuda/device/error.cuh"

namespace atv_test::scf
{
namespace cpu = ATV::cpu;

// Four noncollinear, single-primitive shells. The full Cartesian AO maps
// exercise the production s/p launcher, without an SCF or a new test kernel.
struct PrimitiveQuartet
{
    std::array<double, 4> alpha{0.43, 1.13, 0.71, 1.67}, coefficient{};
    std::array<double, 12> center{0.13, -0.31, 0.27, 1.22, 0.48, -0.53, -0.76, 1.37, 0.64, 0.42, -0.91, 1.51};
    std::array<int, 4> angular{}, start{};
    std::vector<int> ao_shell, ao_cart;
    std::vector<void*> owned;
    cudaStream_t stream = nullptr;
    int n = 0;
    double *d_alpha, *d_coefficient, *d_center, *d_eri = nullptr;
    int *d_angular, *d_start, *d_ao_shell, *d_ao_cart;

    explicit PrimitiveQuartet(int mask)
    {
        ATV_CUDA_CHECK(cudaStreamCreate(&stream));
        const double amplitude[4] = {0.83, -0.61, 1.21, 0.47};
        for (int s = 0; s < 4; ++s)
        {
            angular[s] = (mask >> s) & 1;
            start[s] = n;
            coefficient[s] = amplitude[s] * (angular[s] ? cpu::scf::native::phys_norm_p(alpha[s])
                                                        : cpu::scf::native::phys_norm(alpha[s]));
            for (int cart = 0; cart < (angular[s] ? 3 : 1); ++cart)
            {
                ao_shell.push_back(s);
                ao_cart.push_back(cart);
                ++n;
            }
        }
        d_alpha = copy(alpha);
        d_coefficient = copy(coefficient);
        d_center = copy(center);
        d_angular = copy(angular);
        d_start = copy(start);
        d_ao_shell = copy(ao_shell);
        d_ao_cart = copy(ao_cart);
        allocate(d_eri, n * n * n * n);
        ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    PrimitiveQuartet(const PrimitiveQuartet&) = delete;
    PrimitiveQuartet& operator=(const PrimitiveQuartet&) = delete;
    ~PrimitiveQuartet()
    {
        cudaStreamSynchronize(stream);
        for (void* p : owned)
            cudaFree(p);
        cudaStreamDestroy(stream);
    }

    template <class T>
    void allocate(T*& p, std::size_t count)
    {
        ATV_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        owned.push_back(p);
    }

    template <class Values>
    auto copy(const Values& values) -> Values::value_type*
    {
        using T = Values::value_type;
        T* p = nullptr;
        allocate(p, values.size());
        ATV_CUDA_CHECK(cudaMemcpyAsync(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
        return p;
    }

    [[nodiscard]] cpu::scf::native::ShellBlock block(int s) const
    {
        return {1,          &alpha[s],          &coefficient[s], {center[s * 3], center[s * 3 + 1], center[s * 3 + 2]},
                angular[s], angular[s] ? 3 : 1, start[s]};
    }
};

} // namespace atv_test::scf
