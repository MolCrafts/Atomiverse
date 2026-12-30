/// @file tests/cuda/scf/internal/test_fci_device.cu
/// @brief One CI handoff from fixed canonical orbitals, without SCF.
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/fci_device.cuh"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;

TEST(FCIDevice, EvaluateDeviceMatchesDenseCiAcrossSolverRoutes)
{
    cuda::Context ctx{};
    cuda::Frame frame{};
    for (int n : {4, 5, 6})
    {
        SCOPED_TRACE(n);
        // D = 36, 100, 225. Symmetric factorized ERI including exchange.
        xt::xtensor<double, 2> h = xt::zeros<double>({n, n});
        xt::xtensor<double, 4> g = xt::zeros<double>({n, n, n, n});
        std::vector<double> identity(n * n);
        for (int i = 0; i < n; ++i)
        {
            identity[i + n * i] = 1;
            for (int j = 0; j < n; ++j)
            {
                h(i, j) = i == j ? i - 3.0 : 0.07 / (1 + i + j);
                for (int k = 0; k < n; ++k)
                {
                    for (int l = 0; l < n; ++l)
                        g(i, j, k, l) = 0.1 / ((1 + i + j) * (1 + k + l));
                }
            }
        }
        double nuclear = 0.42;
        auto expected = cpu::scf::internal::dense_ci_solve(h, g, nuclear, 2, 2).energy;
        cuda::scf::SCFWorkspace ws;
        ws.n = n;
        ws.n_occ = 2;
        SystemScalars scalars{};
        scalars.energy = -9 * units::kHartreeInEv;
        auto upload = [](auto** address, const auto* data, size_t count) {
            ATV_CUDA_CHECK(cudaMalloc(address, count * sizeof(*data)));
            ATV_CUDA_CHECK(cudaMemcpy(*address, data, count * sizeof(*data), cudaMemcpyHostToDevice));
        };
        upload(&ws.C, identity.data(), identity.size());
        upload(&ws.Hcore, h.data(), h.size());
        upload(&ws.ERI, g.data(), g.size());
        upload(&ws.d_V_nuc, &nuclear, 1);
        upload(&frame.scalars, &scalars, 1);
        cuda::scf::internal::FCIDevice device({ctx.stream, frame, 0});
        device.prepare_device_(ws, ctx, frame, false);
        device.evaluate_device_(ws, ctx, frame, true);
        EXPECT_NEAR(device.retrieve_result_(ctx), -9, 1e-13);
        EXPECT_NEAR(device.result().e_fci, expected, 1e-10);
        EXPECT_NEAR(device.result().e_corr, expected + 9, 1e-10);
        cudaFree(ws.C);
        cudaFree(ws.Hcore);
        cudaFree(ws.ERI);
        cudaFree(ws.d_V_nuc);
        cudaFree(frame.scalars);
    }
}

TEST(FCIDevice, PrepareDeviceRejectsOversizedSector)
{
    cuda::Context ctx{};
    cuda::Frame frame{};
    cuda::scf::SCFWorkspace ws;
    ws.n = 8;
    ws.n_occ = 4;
    cuda::scf::internal::FCIDevice device({ctx.stream, frame, 0});
    EXPECT_THROW(device.prepare_device_(ws, ctx, frame, false), std::invalid_argument);
}
} // namespace
