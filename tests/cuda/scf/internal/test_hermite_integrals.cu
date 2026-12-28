/// @file tests/cuda/scf/internal/test_hermite_integrals.cu
#include "atomiverse/core/gto.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/rys_eri.h"
#include "atomiverse/cuda/device/compat/cublas_v2.h"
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
    void contracted_pair() {
        // PySCF rhf_high_l.jsonl, contracted shells 4 and 10.
        const double input[] = {0,
                                0,
                                0,
                                .2,
                                -.6,
                                .8,
                                .9,
                                .4,
                                .7470751769771943,
                                .03442592325631634};
        geometry.assign(input, input + 10);
        ws.d_atom_pos = thrust::raw_pointer_cast(geometry.data());
        ws.d_shell_alpha = ws.d_atom_pos + 6;
        ws.d_shell_coeff = ws.d_atom_pos + 8;
    }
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
                     nullptr);
        engine.evaluate(ws, ws.S + nn, ws.S + 2 * nn, nullptr);
    }
};

TEST_F(HermiteIntegrals, DerivativeIndexAddressesLastPlaneBeyondSignedInt) {
    // 215 one-function shells on distinct atoms fit the dense ERI index.
    constexpr int pairs = 215 * 216 / 2;
    constexpr int quartets = pairs * (pairs + 1) / 2;
    constexpr int stride = 3 * pairs * 215 + 4 * quartets;
    EXPECT_EQ(engine.derivative_index(2, stride, stride - 1), 3280080419ULL);
}

TEST_F(HermiteIntegrals, BuildMatchesCpuRysFourGShells) {
    EXPECT_EQ(ws.d_c2s, nullptr);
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

TEST_F(HermiteIntegrals, BuildRestartsBraExpansionInsideKetContraction) {
    // (ps|ss) has nine ket products. Batch 1 starts seven products into
    // the second bra and must refresh it again after two products.
    const double input[] = {0,   0,   0,   1.2, -0.63, 0.44, 0.3,
                            0.7, 1.1, 0.9, 0.4, -0.2,  0.6,  0.8};
    geometry.assign(input, input + 14);
    ws.d_atom_pos = thrust::raw_pointer_cast(geometry.data());
    ws.d_shell_alpha = ws.d_atom_pos + 6;
    ws.d_shell_coeff = ws.d_atom_pos + 10;
    ws.n = 4;
    ATV::cuda::scf::internal::HermiteIntegrals contracted;
    contracted.build(ws, {0, 1}, {0, 1}, {3, 1}, {0, 3}, false, nullptr,
                     nullptr);
    contracted.evaluate(ws, ws.S + nn, ws.S + 2 * nn, nullptr);
    const cpu::scf::native::ShellBlock s{3, input + 6, input + 10, {0, 0, 0},
                                         0, 1,         0};
    const cpu::scf::native::ShellBlock p{
        1, input + 9, input + 13, {1.2, -0.63, 0.44}, 1, 3, 1};
    double ref[3];
    cpu::scf::native::rys_eri_block(p, s, s, s, ref);
    thrust::host_vector<double> got = eri;
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(got[d + 1], ref[d], 1e-10);
}

TEST_F(HermiteIntegrals, ForcesMatchesCpuFourthCenterDerivative) {
    // Zero nuclear charges, W = 0 and two unit diagonal populations
    // leave only the cross term (aa|bb) - (ab|ab)/2 in the derivative.
    std::vector<double> direct(3 * block), exchange(3 * block);
    cpu::scf::native::rys_eri_block_deriv(a, a, b, b, 3, direct.data());
    cpu::scf::native::rys_eri_block_deriv(a, b, a, b, 3, exchange.data());
    // Exercise both ends of the Cartesian batch range and reuse the same
    // reduction workspace with a changed density.
    for (int component : {0, nc - 1}) {
        matrices[3 * nn + component * (n + 1)] = 1;
        matrices[3 * nn + (nc + component) * (n + 1)] = 1;
        engine.forces(ws, nullptr);
        thrust::host_vector<double> got = matrices;
        int index = component * (block - 1) / (nc - 1);
        for (int d = 0; d < 3; d++) {
            double gradient =
                2 * direct[d * block + index] - exchange[d * block + index];
            double force = -gradient * units::kHartreePerBohrInEvPerAngstrom;
            EXPECT_NEAR(got[5 * nn + 2 * d + 1], force, 1e-9 * std::abs(force));
            EXPECT_NEAR(got[5 * nn + 2 * d], -force, 1e-9 * std::abs(force));
        }
        matrices[3 * nn + component * (n + 1)] = 0;
        matrices[3 * nn + (nc + component) * (n + 1)] = 0;
    }
}

TEST_F(HermiteIntegrals, BuildTransformsContractedGPair) {
    contracted_pair();
    ws.n = 18;
    cublasHandle_t handle;
    ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
    ATV::cuda::scf::internal::HermiteIntegrals spherical;
    spherical.build(ws, {4, 4}, {0, 1}, {2, 2}, {0, 0}, true, handle, nullptr);
    spherical.evaluate(ws, ws.S + nn, ws.S + 2 * nn, nullptr);
    // A second geometry must not normalize the normalized shells again.
    spherical.evaluate(ws, ws.S + nn, ws.S + 2 * nn, nullptr);
    thrust::host_vector<double> got = matrices;
    thrust::host_vector<double> integrals = eri;
    ASSERT_NE(ws.d_c2s, nullptr);
    ASSERT_NE(ws.d_nprim, nullptr);
    ASSERT_NE(ws.d_prim_off, nullptr);
    EXPECT_EQ(thrust::device_pointer_cast(ws.d_nprim)[1], 2);
    EXPECT_EQ(thrust::device_pointer_cast(ws.d_prim_off)[1], 0);
    EXPECT_EQ(cublasDestroy(handle), CUBLAS_STATUS_SUCCESS);
    constexpr int i = 4, j = 13;
    EXPECT_NEAR(got[i + 18 * j], -.003987080113879632, 1e-12);
    EXPECT_NEAR(got[nn + i + 18 * j], -.5304462617300343, 1e-12);
    EXPECT_NEAR(integrals[i + 18 * (i + 18 * (j + 18 * j))], .4638698409400606,
                1e-12);
}

TEST_F(HermiteIntegrals, ForcesDifferentiatesContractedGKinetic) {
    contracted_pair();
    ATV::cuda::scf::internal::HermiteIntegrals cart;
    cart.build(ws, {4, 4}, {0, 1}, {2, 2}, {0, 0}, false, nullptr, nullptr);
    cart.evaluate(ws, ws.S + nn, ws.S + 2 * nn, nullptr);
    // Antisymmetrize in P to cancel the quadratic Coulomb/exchange term.
    // Two equal off-diagonal entries give twice ipkin on the first atom.
    constexpr double ipkin[] = {-.6991875367524412, .7755692113420829,
                                -1.034092281789444};
    double odd[3] = {};
    for (int sign : {-1, 1}) {
        matrices[3 * nn + nc] = sign;
        matrices[3 * nn + nc * n] = sign;
        cart.forces(ws, nullptr);
        thrust::host_vector<double> got = matrices;
        for (int d = 0; d < 3; ++d)
            odd[d] += sign * got[5 * nn + 2 * d];
    }
    for (int d = 0; d < 3; ++d)
        EXPECT_NEAR(odd[d] / (4 * units::kHartreePerBohrInEvPerAngstrom),
                    ipkin[d], 1e-12);
}
} // namespace
