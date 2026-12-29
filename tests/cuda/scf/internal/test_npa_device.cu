#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/npa_device.cuh"
#include "atomiverse/cuda/scf/internal/uhf_scf_cycle.cuh"
#include <gtest/gtest.h>

namespace ATV::cuda::scf::internal
{
TEST(NpaDevice, EvaluateMatchesCpuForWeightedValenceAndOpenShell)
{
    using cpu::scf::SlaterDeterminant;
    using cpu::scf::internal::NpaBasis;
    const NpaBasis basis{{1, 1}, {{0, 0, 0, 1, {{0}}}, {1, 0, 0, 1, {{1}}}}, 2};
    const cpu::scf::RealMatrix overlap{{1., 0.6}, {0.6, 1.}};
    const cpu::scf::RealMatrix a{{1.}, {0.}};
    const cpu::scf::RealMatrix b{{0.}, {1.}};
    const double data[] = {1., 0.6, 0.6, 1., 1., 0., 0., 1.};
    double* device = nullptr;
    ATV_CUDA_CHECK(cudaMalloc(&device, sizeof(data)));
    ATV_CUDA_CHECK(cudaMemcpy(device, data, sizeof(data), cudaMemcpyHostToDevice));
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
    for (bool open : {false, true})
    {
        const auto det =
            open ? SlaterDeterminant{a, {0.}, {1.}, 1, b, {0.}, {1.}, 1} : SlaterDeterminant{a, {0.}, {1.}, 1};
        const auto expected = basis.populations(overlap, det);
        property.evaluate(ws, open ? &beta : nullptr);
        ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
        const auto actual = property.result();
        for (int i = 0; i < 2; ++i)
        {
            for (int spin = 0; spin < 2; ++spin)
                EXPECT_NEAR(actual[i][spin], expected[i][spin], 1e-9 * expected[i][spin]);
        }
    }
    ATV_CUDA_CHECK(cudaFree(device));
}

TEST(NpaDevice, EvaluateRejectsNonorthogonalityBeyondFirstTile)
{
    constexpr int n = 33;
    cpu::scf::internal::NpaBasis basis;
    basis.dimension = n;
    basis.species.assign(n, 1);
    std::vector<double> data(2 * n * n);
    for (int i = 0; i < n; ++i)
    {
        basis.groups.push_back({i, 0, 0, 1, {{i}}});
        data[i * (n + 1)] = data[n * n + i * (n + 1)] = 1.;
    }
    double* device = nullptr;
    const auto bytes = data.size() * sizeof(double);
    ATV_CUDA_CHECK(cudaMalloc(&device, bytes));
    cuda::Frame frame;
    NpaDevice property({nullptr, frame, 0});
    property.build(basis);
    SCFWorkspace ws;
    ws.n = ws.n_occ = n;
    ws.S = device;
    ws.C = device + n * n;
    auto evaluate = [&] {
        ATV_CUDA_CHECK(cudaMemcpy(device, data.data(), bytes, cudaMemcpyHostToDevice));
        property.evaluate(ws, nullptr);
        ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    };
    evaluate();
    for (const auto& atom : property.result())
        EXPECT_NEAR(atom[0], 1., 1e-12);
    // Reuse the output with a beta channel that ends at the tile boundary.
    UhfBeta beta;
    beta.n_occ = n - 1;
    beta.C = ws.C;
    property.evaluate(ws, &beta);
    ATV_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    const auto populations = property.result();
    for (int i = 0; i < n; ++i)
    {
        EXPECT_NEAR(populations[i][0], 1., 1e-12);
        EXPECT_NEAR(populations[i][1], i < n - 1 ? 1. : 0., 1e-12);
    }
    // Couple the first and last columns across tiles. For C = I the
    // weighted Gram matrix is a scalar multiple of S. Each population
    // is the squared row norm of sqrt(S), hence S_ii = 1.
    data[n - 1] = data[n * (n - 1)] = 0.4;
    evaluate();
    for (const auto& atom : property.result())
    {
        EXPECT_NEAR(atom[0], 1., 1e-12);
        EXPECT_EQ(atom[0], atom[1]);
    }
    data[n - 1] = data[n * (n - 1)] = 0.;
    // An asymmetric final pair cannot be whitened by a symmetric solve.
    data[n * n - 2] = 1e-5;
    evaluate();
    try
    {
        static_cast<void>(property.result());
        FAIL() << "accepted a nonorthogonal basis";
    }
    catch (const std::runtime_error& e)
    {
        EXPECT_STREQ(e.what(), "NPA: nonorthogonal natural orbitals");
    }
    ATV_CUDA_CHECK(cudaFree(device));
}
} // namespace ATV::cuda::scf::internal
