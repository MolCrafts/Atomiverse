/// @file tests/cuda/scf/internal/test_hermite_integrals.cu
#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "atomiverse/cuda/scf/internal/hermite_integrals.cuh"
#include <gtest/gtest.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

using namespace ATV;

namespace {
class HermiteIntegrals : public ::testing::Test {
  protected:
    static constexpr int nc = 15, n = 2 * nc, nn = n * n,
                         block = nc * nc * nc * nc;
    const double alpha = 0.9, coeff = phys_norm_g(alpha);
    const cpu::scf::native::ShellBlock a{1, &alpha, &coeff, {0, 0, 0},
                                         4, nc,     0};
    const cpu::scf::native::ShellBlock b{1, &alpha, &coeff, {1.2, -0.63, 0.44},
                                         4, nc,     nc};
    thrust::device_vector<double> geometry, matrices, eri;
    thrust::device_vector<int> z;
    ATV::cuda::scf::SCFWorkspace ws;
    ATV::cuda::scf::internal::HermiteIntegrals engine;
    void SetUp() override {
        const double input[] = {0,           0,           0,     b.center[0],
                                b.center[1], b.center[2], alpha, alpha,
                                coeff,       coeff};
        geometry.assign(input, input + 10);
        matrices.resize(5 * nn + 6);
        eri.resize(nn * nn);
        z.resize(2, 0);
        ws.n = n;
        ws.natm = ws.n_shells = 2;
        ws.d_atom_Z = thrust::raw_pointer_cast(z.data());
        ws.d_atom_pos = thrust::raw_pointer_cast(geometry.data());
        ws.d_shell_alpha = ws.d_atom_pos + 6;
        ws.d_shell_coeff = ws.d_atom_pos + 8;
        ws.S = thrust::raw_pointer_cast(matrices.data());
        ws.P = ws.S + 3 * nn;
        ws.d_W = ws.P + nn;
        ws.d_gradient = ws.d_W + nn;
        ws.ERI = thrust::raw_pointer_cast(eri.data());
        engine.build(ws, {4, 4}, {0, 1}, {1, 1}, {0, 1}, false, nullptr,
                     ws.S + nn, ws.S + 2 * nn, nullptr);
    }
};

TEST_F(HermiteIntegrals, BuildMatchesCpuRysFourGShells) {
    std::vector<double> ref(block);
    cpu::scf::native::rys_eri_block(a, b, b, b, ref.data());
    thrust::host_vector<double> got = eri;
    for (int i = 0; i < nc; i++)
        for (int j = nc; j < n; j++)
            for (int k = nc; k < n; k++)
                for (int l = nc; l < n; l++) {
                    int index = ((i * nc + j - nc) * nc + k - nc) * nc + l - nc;
                    ASSERT_NEAR(got[i + n * (j + n * (k + n * l))], ref[index],
                                1e-10)
                        << index;
                    ASSERT_NEAR(got[l + n * (k + n * (j + n * i))], ref[index],
                                1e-10)
                        << index;
                }
}

TEST_F(HermiteIntegrals, ForcesMatchesCpuFourthCenterDerivative) {
    // Zero nuclear charges, W = 0 and two unit diagonal populations
    // leave only the cross term (aa|bb) - (ab|ab)/2 in the derivative.
    matrices[3 * nn] = 1;
    matrices[3 * nn + nc * (n + 1)] = 1;
    engine.forces(ws, nullptr);
    thrust::host_vector<double> got = matrices;
    std::vector<double> direct(3 * block), exchange(3 * block);
    cpu::scf::native::rys_eri_block_deriv(a, a, b, b, 3, direct.data());
    cpu::scf::native::rys_eri_block_deriv(a, b, a, b, 3, exchange.data());
    for (int d = 0; d < 3; d++) {
        double gradient = 2 * direct[d * block] - exchange[d * block];
        double force = -gradient * units::kHartreePerBohrInEvPerAngstrom;
        EXPECT_NEAR(got[5 * nn + 2 * d + 1], force, 1e-9 * std::abs(force));
        EXPECT_NEAR(got[5 * nn + 2 * d], -force, 1e-9 * std::abs(force));
    }
}
} // namespace
