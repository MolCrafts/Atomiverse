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
                     ws.S + nn, ws.S + 2 * nn, nullptr);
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

TEST_F(HermiteIntegrals, ForcesMatchesCpuLoneCenterInEachPosition) {
    // Four identical s functions, one displaced. Extract the P32 P10
    // coefficient with symmetric densities of both signs. This cancels
    // one-body terms and leaves four direct minus two exchange integrals,
    // all equal because the other three functions coincide.
    ws.n = ws.n_shells = 4;
    for (int lone = 0; lone < 4; ++lone) {
        SCOPED_TRACE(lone);
        std::vector<int> atoms(4, 0);
        atoms[3 - lone] = 1; // canonical order (32|10)
        ATV::cuda::scf::internal::HermiteIntegrals cart;
        cart.build(ws, {0, 0, 0, 0}, atoms, {1, 1, 1, 1}, {0, 0, 0, 0}, false,
                   nullptr, ws.S + nn, ws.S + 2 * nn, nullptr);
        double cross[6] = {};
        for (int x : {-1, 1})
            for (int y : {-1, 1}) {
                matrices[3 * nn + 14] = matrices[3 * nn + 11] = x;
                matrices[3 * nn + 4] = matrices[3 * nn + 1] = y;
                cart.forces(ws, nullptr);
                thrust::host_vector<double> got = matrices;
                for (int k = 0; k < 6; ++k)
                    cross[k] += x * y * got[5 * nn + k] / 4;
            }
        cpu::scf::native::ShellBlock shells[4] = {a, a, a, a};
        shells[lone] = b;
        for (auto& shell : shells) {
            shell.l = 0;
            shell.n_cart = 1;
        }
        double grad[3] = {};
        cpu::scf::native::rys_eri_block_deriv(shells[0], shells[1], shells[2],
                                              shells[3], lone, grad);
        for (int d = 0; d < 3; ++d) {
            double force = -2 * grad[d] * units::kHartreePerBohrInEvPerAngstrom;
            EXPECT_NEAR(cross[2 * d + 1], force, 1e-9 * std::abs(force));
            EXPECT_NEAR(cross[2 * d], -force, 1e-9 * std::abs(force));
        }
    }
}

TEST_F(HermiteIntegrals, BuildTransformsContractedGPair) {
    contracted_pair();
    ws.n = 18;
    cublasHandle_t handle;
    ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
    ATV::cuda::scf::internal::HermiteIntegrals spherical;
    spherical.build(ws, {4, 4}, {0, 1}, {2, 2}, {0, 0}, true, handle, ws.S + nn,
                    ws.S + 2 * nn, nullptr);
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
    cart.build(ws, {4, 4}, {0, 1}, {2, 2}, {0, 0}, false, nullptr, ws.S + nn,
               ws.S + 2 * nn, nullptr);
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
