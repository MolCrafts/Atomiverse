#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/npa_device.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include <gtest/gtest.h>

namespace ATV::cuda::scf::internal {
TEST(NpaDevice, EvaluateMatchesCpuForWeightedValenceAndOpenShell) {
    using cpu::scf::SlaterDeterminant;
    using cpu::scf::internal::NpaBasis;
    const NpaBasis basis{{1, 1}, {{0, 0, 0, 1, {{0}}}, {1, 0, 0, 1, {{1}}}}, 2};
    const cpu::scf::RealMatrix overlap{{1., 0.6}, {0.6, 1.}};
    const cpu::scf::RealMatrix a{{1.}, {0.}}, b{{0.}, {1.}};
    const double data[] = {1., 0.6, 0.6, 1., 1., 0., 0., 1.};
    double* device = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(data)));
    ATV_CUDA_CHECK(
        cudaMemcpy(device, data, sizeof(data), cudaMemcpyHostToDevice));
    cuda::Frame frame;
    NpaDevice property({nullptr, frame, 0});
    property.build(basis);
    SCFWorkspace ws;
    ws.n = 2;
    ws.n_occ = 1;
    ws.S = device;
    ws.C = device + 4;
    UhfBeta beta;
    beta.n_occ = 1;
    beta.C = device + 6;
    for (bool open : {false, true}) {
        const auto det =
            open ? SlaterDeterminant{a, {0.}, {1.}, 1, b, {0.}, {1.}, 1}
                 : SlaterDeterminant{a, {0.}, {1.}, 1};
        const auto expected = basis.populations(overlap, det);
        property.evaluate(ws, open ? &beta : nullptr);
        ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
        const auto actual = property.result();
        for (int i = 0; i < 2; ++i)
            for (int spin = 0; spin < 2; ++spin)
                EXPECT_NEAR(actual[i][spin], expected[i][spin],
                            1e-9 * expected[i][spin]);
    }
    ATV_CUDA_CHECK(cudaFree(device));
}
} // namespace ATV::cuda::scf::internal
