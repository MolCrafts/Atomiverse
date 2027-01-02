/// @file tests/cuda/semiempirical/internal/nddo_two_center_helpers.h
/// @brief Shared eight-atom CHNO fixture base for the CUDA NDDO pair
///        primitives: test_nddo_two_electron.cu, test_nddo_hcore.cu and
///        test_nddo_forces.cu each derive their own fixture (named after the
///        tested source file) from it. Parameter: false = AM1, true = RM1.
#pragma once

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_derivative.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_fock.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_forces.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_hcore.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_two_electron.cuh"

#include "atomiverse/cpu/semiempirical/nddo_fock.h"
#include "atomiverse/cpu/semiempirical/nddo_hcore.h"
#include "atomiverse/cpu/semiempirical/nddo_two_electron.h"
#include "atomiverse/semiempirical/am1_parameters.h"
#include "atomiverse/semiempirical/rm1_parameters.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

#include <atomiverse/cuda/device/compat/cuda_runtime.h>

namespace atv_test::semiempirical
{

namespace gpu = ATV::cuda::semiempirical::internal;
namespace cpu = ATV::cpu::semiempirical;

class NddoTwoCenterFixture : public ::testing::TestWithParam<bool>
{
  public:
    static constexpr int na = 8, n = 26, nn = n * n, np = na * (na - 1) / 2;
    cpu::NDDOSystem system;
    gpu::NddoRows rows;
    std::array<int2, np> partners{};
    std::array<double, na> x{0.0, 1.1, 0.0, 0.0, 0.2, 2.7, -0.8, 1.6};
    std::array<double, na> y{0.0, 0.0, 1.5, 0.0, 0.8, -0.4, 0.4, 2.2};
    std::array<double, na> z{0.0, 0.0, 0.0, -1.2, 1.3, 0.6, 2.1, -0.7};
    ATV::cpu::Frame reference{na};
    ATV::cpu::Span<ATV::StorageReal> hx = reference.span(ATV::kAtom_x);
    ATV::cpu::Span<ATV::StorageReal> hy = reference.span(ATV::kAtom_y);
    ATV::cpu::Span<ATV::StorageReal> hz = reference.span(ATV::kAtom_z);
    std::array<gpu::NDDOAtom, na> descriptors{};
    std::vector<double> density, spin, hcore, packed_p, packed_spin, packed_h;
    cudaStream_t stream = nullptr;
    gpu::NDDOAtom* atoms = nullptr;
    double* data = nullptr;
    double *dp = nullptr, *ds = nullptr, *dh = nullptr, *df = nullptr, *dx = nullptr, *dy = nullptr, *dz = nullptr,
           *tiles = nullptr, *energy = nullptr;
    int* status = nullptr;
    void* scratch = nullptr;
    std::size_t scratch_bytes = 0;

    void upload_geometry()
    {
        bool finite = true;
        for (int i = 0; i < na; ++i)
        {
            // Compare the same represented coordinates in storage-float builds.
            hx[i] = x[i];
            hy[i] = y[i];
            hz[i] = z[i];
            x[i] = hx[i];
            y[i] = hy[i];
            z[i] = hz[i];
            finite = finite && std::isfinite(x[i]) && std::isfinite(y[i]) && std::isfinite(z[i]);
        }
        // Non-finite inputs exercise device error reporting only. Discard
        // the old rows and prepare the CPU reference again on retry.
        if (finite)
            system.neighbors.prepare(reference);
        else
            system.neighbors = {};
        ASSERT_EQ(cudaMemcpyAsync(dx, x.data(), sizeof(x), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dy, y.data(), sizeof(y), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dz, z.data(), sizeof(z), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }

    void SetUp() override
    {
        const std::array<int, na> zs{1, 6, 7, 8, 1, 6, 7, 8};
        int first = 0;
        for (int i = 0; i < na; ++i)
        {
            const auto* p =
                GetParam() ? ATV::semiempirical::rm1_parameter(zs[i]) : ATV::semiempirical::am1_parameter(zs[i]);
            ASSERT_NE(p, nullptr);
            reference.span(ATV::kAtom_atomic_number)[i] = zs[i];
            cpu::NDDOAtom a;
            a.atomic_number = zs[i];
            a.first_ao = first;
            a.n_orbitals = p->n_orbitals;
            a.last_ao = first + a.n_orbitals - 1;
            a.core_charge = p->core_charge;
            a.params = p;
            system.atoms.push_back(a);
            descriptors[i] = {first,  p->n_orbitals, p->core_charge, p->uss, p->upp, p->gss, p->gsp, p->gpp,
                              p->gp2, p->hsp,        p->dd,          p->qq,  p->am,  p->ad,  p->aq};
            auto& d = descriptors[i];
            d.atomic_number = p->atomic_number;
            d.zs = p->zs;
            d.zp = p->zp;
            d.betas = p->betas;
            d.betap = p->betap;
            d.alp = p->alp;
            for (int g = 0; g < 4; ++g)
            {
                d.guess1[g] = p->guess1[g];
                d.guess2[g] = p->guess2[g];
                d.guess3[g] = p->guess3[g];
            }
            first += a.n_orbitals;
        }
        ASSERT_EQ(first, n);
        system.n_orbitals = n;
        density.resize(nn);
        spin.resize(nn);
        hcore.resize(nn);
        packed_p.resize(n * (n + 1) / 2);
        packed_spin.resize(packed_p.size());
        packed_h.resize(packed_p.size());
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i <= j; ++i)
            {
                const double p = i == j ? 0.7 + 0.01 * i : 0.06 * std::sin(i + 0.4 * j);
                const double s = p * (0.3 + 0.01 * (i + j));
                const double h = i == j ? -7.0 - i : 0.2 * std::cos(0.3 * i + j);
                density[j * n + i] = density[i * n + j] = p;
                spin[j * n + i] = spin[i * n + j] = s;
                hcore[j * n + i] = hcore[i * n + j] = h;
                packed_p[cpu::packed_index(i, j)] = p;
                packed_spin[cpu::packed_index(i, j)] = s;
                packed_h[cpu::packed_index(i, j)] = h;
            }
        }
        ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&atoms, sizeof(descriptors)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&data, (4 * nn + 3 * na + np * 100 + 1) * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&status, sizeof(int)), cudaSuccess);
        dp = data;
        ds = dp + nn;
        dh = ds + nn;
        df = dh + nn;
        dx = df + nn;
        dy = dx + na;
        dz = dy + na;
        tiles = dz + na;
        energy = tiles + np * 100;
        ASSERT_EQ(cudaMemcpyAsync(atoms, descriptors.data(), sizeof(descriptors), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dp, density.data(), nn * sizeof(double), cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(ds, spin.data(), nn * sizeof(double), cudaMemcpyHostToDevice, stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dh, hcore.data(), nn * sizeof(double), cudaMemcpyHostToDevice, stream), cudaSuccess);
        upload_geometry();
        auto frame = ATV::cpu::to_cuda(reference);
        ATV::cuda::Context ctx{};
        ctx.stream = stream;
        gpu::NddoNeighbors neighbors;
        neighbors.build(ctx, frame);
        neighbors.launch(ctx, frame);
        rows.reserve(na);
        rows.pack(ctx.md.pair_list, stream);
        ASSERT_EQ(
            cudaMemcpyAsync(partners.data(), rows.view().entries, sizeof(partners), cudaMemcpyDeviceToHost, stream),
            cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        neighbors.destroy(ctx, frame);
        ATV::cuda::destroy(frame);
        scratch_bytes = gpu::electronic_energy_workspace_bytes(n);
        ASSERT_EQ(cudaMalloc(&scratch, scratch_bytes), cudaSuccess);
    }

    void TearDown() override
    {
        if (stream)
            EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(cudaFree(scratch), cudaSuccess);
        EXPECT_EQ(cudaFree(status), cudaSuccess);
        EXPECT_EQ(cudaFree(data), cudaSuccess);
        EXPECT_EQ(cudaFree(atoms), cudaSuccess);
        if (stream)
            EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
};

} // namespace atv_test::semiempirical
