#include "../../../cpu/path/internal/pimd_helpers.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/path/internal/pimd_modes.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/path/internal/pimd_modes.cuh"
#include <cmath>
#include <gtest/gtest.h>
#include <numeric>
#include <vector>

namespace
{
using namespace ATV;
TEST(PimdModes, AdvanceMatchesPinnedImpulseAndReversesMatchedState)
{
    cpu::Frame f(1);
    for (const auto& pin : atv_test::pimd_impulses)
    {
        f.span(kAtom_x)[0] = 1.25;
        f.span(kAtom_vx)[0] = .25;
        const int p = static_cast<int>(pin.x.size());
        cpu::path::internal::PimdModes ref(f, p, pin.mass, pin.thermal, pin.spring, pin.trap, 1);
        ATV::cuda::path::internal::PimdModes gpu(f, p, pin.mass, pin.thermal, pin.spring, pin.trap, 1);
        for (int j = 1; j < p; ++j)
        {
            const double b = ref.basis(0, j);
            ref.positions()[3 * j] = .4 * b;
            ref.velocities()[3 * j] = -.35 * b;
        }
        // y and z also exercise the paired sine modes.
        // Finish private-stream initialization before default-stream writes.
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
        const std::vector<double> q(ref.positions().begin(), ref.positions().end());
        const std::vector<double> v(ref.velocities().begin(), ref.velocities().end());
        const auto bytes = q.size() * sizeof(double);
        ATV_CUDA_CHECK(cudaMemcpy(gpu.positions(), q.data(), bytes, cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(gpu.velocities(), v.data(), bytes, cudaMemcpyHostToDevice));
        ref.advance(pin.time);
        gpu.advance(pin.time);
        const auto modal = ref.positions();
        const double rg = std::inner_product(modal.begin() + 3, modal.end(), modal.begin() + 3, 0.) / p;
        EXPECT_NEAR(gpu.retrieve(f), rg, 1e-9 * rg);
        std::vector<double> x(q.size());
        std::vector<double> u(q.size());
        auto read = [&] {
            ATV_CUDA_CHECK(cudaMemcpy(x.data(), gpu.positions(), bytes, cudaMemcpyDeviceToHost));
            ATV_CUDA_CHECK(cudaMemcpy(u.data(), gpu.velocities(), bytes, cudaMemcpyDeviceToHost));
        };
        read();
        for (int s = 0; s < p; ++s)
        {
            double pos = 0;
            double vel = 0;
            for (int j = 0; j < p; ++j)
            {
                pos += ref.basis(s, j) * x[3 * j];
                vel += ref.basis(s, j) * u[3 * j];
            }
            EXPECT_NEAR(pos, pin.x[s], 1e-12);
            EXPECT_NEAR(vel, pin.vx[s], 1e-12);
        }
        gpu.advance(-pin.time);
        gpu.retrieve(f);
        read();
        for (std::size_t i = 0; i < q.size(); ++i)
        {
            EXPECT_NEAR(x[i], q[i], 1e-12);
            EXPECT_NEAR(u[i], v[i], 1e-12);
        }
    }
}
} // namespace
